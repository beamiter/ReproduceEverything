"""Fixed observational feature/state coverage; never selects training or updates models."""
import argparse,collections,csv,hashlib,json,math,pathlib
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from train_support import difference

def read(path):
    with pathlib.Path(path).open() as stream:return list(csv.DictReader(stream))
def digest(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def sign(value):return 'negative' if float(value)<-.02 else 'positive' if float(value)>.02 else 'near_zero'
def group(row):return row['side']+'_'+row['driver']+'_'+sign(row['desired_steer'])
def distribution(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),min=float(a.min()),median=float(np.median(a)),mean=float(a.mean()),p95=float(np.quantile(a,.95)),max=float(a.max())) if len(a) else dict(n=0)
def pair_distances(values,metric):
    x=np.asarray(values,dtype=np.float64);squares=np.sum(x*x,axis=1)
    if metric=='rms':return np.sqrt(np.maximum(0.,(squares[:,None]+squares[None,:]-2*x@x.T)/x.shape[1]))
    if metric!='cosine':raise ValueError('fixed metric only')
    norms=np.sqrt(squares);unit=x/np.where(norms>0,norms,1)[:,None];d=1-np.clip(unit@unit.T,-1,1)
    d[(norms==0)[:,None]&(norms==0)[None,:]]=0
    return d
def region_features(rgb):
    values=[];names=[]
    for yi,(a,b) in enumerate(((0,20),(20,40))):
        for xi,(c,d) in enumerate(((0,21),(21,43),(43,64))):
            region=rgb[a:b,c:d];gray=region@np.array([.299,.587,.114]);prefix=('upper','lower')[yi]+'_'+('left','center','right')[xi]
            values.extend(np.mean(region,axis=(0,1)));values.extend(np.std(region,axis=(0,1)))
            values.extend([np.mean(np.abs(np.diff(gray,axis=1))),np.mean(np.abs(np.diff(gray,axis=0)))])
            names.extend(prefix+'_'+k for k in ['Rmean','Gmean','Bmean','Rstd','Gstd','Bstd','edge_x','edge_y'])
    return np.asarray(values),names
def nearest(distances,query,refs):
    # Refs are sorted by the frozen union's ascending global indices.
    return int(refs[np.argmin(distances[query,refs])]) if len(refs) else None
def pool_indices(rows,train,q,pool):
    if pool=='all_train':return list(train)
    if pool=='same_side':return [i for i in train if rows[i]['side']==rows[q]['side']]
    if pool=='same_stratum':return [i for i in train if group(rows[i])==group(rows[q])]
    if pool=='loo':return [i for i in train if i!=q]
    if pool=='cross_episode_loo':return [i for i in train if rows[i]['episode']!=rows[q]['episode']]
    raise ValueError('fixed reference pool only')
def state_nearest(row,candidates,limits):
    if not candidates:return dict(reference_count=0)
    delta=np.asarray([[difference(row,r,k)/v for k,v in limits.items()] for r in candidates]);worst=np.max(delta,axis=1);j=int(np.argmin(worst))
    return dict(reference_count=len(candidates),nearest_uid=candidates[j]['uid'],distance=float(worst[j]),joint_matches=int(np.sum(worst<=1)),normalized_differences=dict(zip(limits,map(float,delta[j]))))
def write_csv(path,rows):
    with path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def audit(root):
    root=pathlib.Path(root);plan=json.loads((root/'contract.json').read_text());paths=tomli.loads((root/'paths.toml').read_text());data=tomli.loads(pathlib.Path(paths['data_plan']).read_text());output=root/'analysis'
    if output.exists():raise ValueError('analysis exists; no implicit repeat')
    for path,h in plan['inputs'].items():assert digest(path)==h,path
    output.mkdir();rows=read(paths['union_manifest']);assert len(rows)==240
    indices={int(r['index']):i for i,r in enumerate(rows)};dev=[indices[int(r['index'])] for r in read(data['development'])];assert len(dev)==96
    pixels=[];regions=[]
    for r in rows:
        raw=pathlib.Path(r['file']).read_bytes();assert len(raw)==7680
        rgb=np.frombuffer(raw,np.uint8).reshape(40,64,3).astype(np.float64)/255;pixels.append(rgb.flatten());descriptor,names=region_features(rgb);regions.append(descriptor)
    pixel_dist=pair_distances(pixels,'rms');region_dist=pair_distances(regions,'rms');regional=np.asarray(regions)
    feature_summary=tomli.loads((root/'features/summary.toml').read_text());assert feature_summary['forwards']==4 and feature_summary['gradients']==feature_summary['optimizer_steps']==0
    results={};nn_records=[];state_records=[];case_records=[];queries=0;matrices=2
    for arm,key in [('old_two','old_manifest'),('new_six','new_manifest')]:
        train=sorted(indices[int(r['index'])] for r in read(data[key]));assert len(train)==128 and not set(train)&set(dev)
        folder=root/'features'/arm;meta=tomli.loads((folder/'features.toml').read_text());features={}
        for f in meta['files']:
            assert digest(folder/f['file'])==f['sha256'];features[f['name']]=np.fromfile(folder/f['file'],dtype='<f4').reshape((f['dimensions'],240),order='F').T
        assert set(features)=={'conv1','conv2','conv3','dense48','head32','actions'}
        predicted=features['actions'][:,0];group_stats={};pred_lookup={r['source_index']:r for role in ['train','development'] for r in read(pathlib.Path(paths[arm+'_checkpoint']).parent/('final-'+role+'.csv'))}
        max_prior_delta=0
        for q in train+dev:
            max_prior_delta=max(max_prior_delta,abs(float(predicted[q])-float(pred_lookup[rows[q]['index']]['steer_pred'])));assert max_prior_delta<=2e-6
            r=rows[q];wrong=abs(float(r['desired_steer']))>.02 and float(r['desired_steer'])*float(predicted[q])<0
            case_records.append(dict(arm=arm,index=r['index'],uid=r['uid'],group=group(r),role='train' if q in train else 'development',episode=r['episode'],source_frame=r['source_frame'],target=float(r['desired_steer']),prediction=float(predicted[q]),wrong=wrong,obvious_wrong=wrong and abs(predicted[q])>.05))
        for role,items in [('train',train),('development',dev)]:
            group_stats[role]={}
            for g in sorted({group(rows[i]) for i in items}):
                chosen=[i for i in items if group(rows[i])==g];source=[rows[i] for i in chosen]
                group_stats[role][g]=dict(samples=len(chosen),unique_images=len({r['tensor_sha256'] for r in source}),episodes=sorted({r['episode'] for r in source}),frames=[int(r['source_frame']) for r in source],fields={k:distribution([float(r[k]) for r in source]) for k in ['desired_steer','speed','cte','heading','progress','cloudiness','sun_altitude','sun_azimuth']},measured_weather_samples=sum(r['weather_basis']=='seed_expected_and_new_measured' for r in source),regional_mean=dict(zip(names,map(float,np.mean(regional[chosen],axis=0)))),regional_std=dict(zip(names,map(float,np.std(regional[chosen],axis=0)))))
        space_summary={}
        for space in plan['spaces']:
            if space=='pixel_rms':distances=pixel_dist
            elif space=='region_rms':distances=region_dist
            else:distances=pair_distances(features[space],'rms' if space=='actions' else 'cosine');matrices+=1
            bypool=collections.defaultdict(list)
            for role,items,pools in [('train',train,['loo','cross_episode_loo']),('development',dev,['all_train','same_side','same_stratum'])]:
                for pool in pools:
                    for q in items:
                        queries+=1;refs=pool_indices(rows,train,q,pool);j=nearest(distances,q,refs);r=rows[q];wrong=abs(float(r['desired_steer']))>.02 and predicted[q]*float(r['desired_steer'])<0
                        record=dict(arm=arm,role=role,pool=pool,space=space,query_index=r['index'],query_uid=r['uid'],query_episode=r['episode'],query_frame=r['source_frame'],query_group=group(r),query_target=r['desired_steer'],query_prediction=float(predicted[q]),query_wrong=bool(wrong),query_obvious_wrong=bool(wrong and abs(predicted[q])>.05),reference_count=len(refs),nearest_index=rows[j]['index'] if j is not None else '',nearest_uid=rows[j]['uid'] if j is not None else '',nearest_episode=rows[j]['episode'] if j is not None else '',nearest_group=group(rows[j]) if j is not None else '',nearest_target=rows[j]['desired_steer'] if j is not None else '',nearest_prediction=float(predicted[j]) if j is not None else '',distance=float(distances[q,j]) if j is not None else '',same_episode=rows[j]['episode']==r['episode'] if j is not None else False)
                        for field in ['speed','cte','heading','progress','desired_steer','cloudiness','sun_altitude','sun_azimuth']:record['delta_'+field]=difference(r,rows[j],field) if j is not None else ''
                        nn_records.append(record);bypool[role+'/'+pool].append(record)
            train_loo=distribution([r['distance'] for r in bypool['train/loo']]);threshold=train_loo['p95'];parts={}
            for rolepool,records in bypool.items():
                parts[rolepool]={}
                for g in ['all',*sorted({r['query_group'] for r in records})]:
                    selected=[r for r in records if g=='all' or r['query_group']==g];valid=[r for r in selected if r['reference_count']]
                    parts[rolepool][g]=dict(queries=len(selected),empty=len(selected)-len(valid),distance=distribution([r['distance'] for r in valid]),above_train_loo_p95=sum(r['distance']>threshold for r in valid),wrong=sum(r['query_wrong'] for r in valid),nearest_same_group=sum(r['nearest_group']==r['query_group'] for r in valid),same_episode_neighbors=sum(r['same_episode'] for r in valid))
            space_summary[space]=dict(train_loo_p95=threshold,parts=parts)
        for profile,limits in plan['state_profiles'].items():
            for pool in ['all_train','same_side','same_stratum']:
                for q in dev:
                    refs=pool_indices(rows,train,q,pool);match=state_nearest(rows[q],[rows[i] for i in refs],limits)
                    state_records.append(dict(arm=arm,profile=profile,pool=pool,query_index=rows[q]['index'],query_uid=rows[q]['uid'],query_group=group(rows[q]),**match))
        results[arm]=dict(metadata=group_stats,spaces=space_summary,max_prior_steer_prediction_delta=max_prior_delta)
    assert queries==8704 and matrices==14 and len(state_records)==1728
    write_csv(output/'neighbors.csv',nn_records);write_csv(output/'cases.csv',case_records)
    (output/'state-queries.json').write_text(json.dumps(state_records,indent=2)+'\n');(output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    counts=dict(model_forwards=4,sample_model_passes=960,unique_inputs=240,distance_matrices=matrices,distance_matrix_entries=matrices*240*240,nearest_queries=queries,empty_reference_queries=sum(not r['reference_count'] for r in nn_records),state_queries=len(state_records),gradients=0,optimizer_steps=0,counterfactuals=0,training=0,carla=0,heldout=0)
    (output/'counts.json').write_text(json.dumps(counts,indent=2)+'\n');print(json.dumps(counts),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();audit(a.run)
