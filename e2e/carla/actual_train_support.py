"""Full actual-optimizer manifest lineage/exposure audit and fixed cached support matching."""
import argparse,collections,csv,json,math,os,pathlib,shutil,subprocess
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from identifiability_audit import Sources,teacher,tensor,input_hash,sha,write
from state_support_audit import VARIABLES,curvature,run as match_run
from sidecar import clipped_control
REPO=pathlib.Path(__file__).resolve().parents[2]
MODEL_SHA='4a2fbf6a91af4ae9d772823c9840a92486d99209c0f0223ae9c70cb69d532614'


def csvrows(path):return list(csv.DictReader(path.open()))
def unique_cache_index(rows):
    result={}
    for i,r in enumerate(rows):
        if r['group']=='TRAIN' and 'fresh' in r['reference'].split('|'):
            if r['input_sha256'] in result:raise ValueError('duplicate actual optimizer input cache')
            result[r['input_sha256']]=i
    if len(result)!=512:raise ValueError('all512actual inputs must have verified cached features')
    return result


def verify_loader_row(row,source):
    dataset,frame,control,meta=source
    if row['role']!='train' or meta['split']!='train' or meta['map']!='Town01' or str(dataset)!=row['source_dataset']:raise ValueError('not actual legalTRAIN source')
    if pathlib.Path(row['file']).name!=frame['file'] or any(row[k]!=frame[k] for k in ('source_frame','target_frame')):raise ValueError('optimizer globalindex/source row mismatch')
    if int(frame['target_frame'])!=int(frame['source_frame'])+1 or row['driver']!=control['driver'] or any(frame[k]!=control[k] for k in ('file','episode','source_frame','target_frame')):raise ValueError('native action/label alignment mismatch')
    if abs(float(row['speed'])-float(frame['speed']))>1e-6 or abs(float(row['desired_steer'])-float(control['desired_steer']))>1e-6 or abs(float(row['desired_drive'])-float(control['desired_throttle'])+float(control['desired_brake']))>1e-6:raise ValueError('actual loaded speed/target mismatch')


def freeze(base,root):
    base=pathlib.Path(base).resolve();root=pathlib.Path(root).resolve()
    if root.exists():raise ValueError('new full-manifest audit directory required')
    proposal=base/'carla-state-support-evidence/NEXT_ACTUAL_TRAIN_PROTOCOL.json';p=json.loads(proposal.read_text());oldrun=base/'carla-state-support-evidence/run-v1';oldplan=json.loads((oldrun/'protocol.json').read_text());assert p['max_pair_comparisons']==20480 and p['minimum_matches_per_DEV_episode']==5
    plan=dict(oldplan,version='actual_optimized512_support_v2',proposal_sha256=sha(proposal),max_pairs=20480,reference_reuse='all512actualoptimizedslots;episode reuse reported',result_limits='GTmatching diagnostics only;all512actualoptimizedinputs,not justsourceepisodes;approximate lane state/target,not identical3Dscene or causal appearanceisolation;no newdrivingscore',actual_manifest_size=512,exposure_verification='replay originalJulia1.12.6MersenneTwister orderseed1209001againstall1600logged slot hashes;slot->manifest row mapping',neural_forwards=0)
    root.mkdir(parents=True);write(root/'protocol.json',plan);(root/'protocol.sha256').write_text(sha(root/'protocol.json')+'\n');src=Sources();src.track(proposal);src.track(oldrun/'protocol.json');learning=base/'carla-multiroad-evidence/study-v3/learning';loader=tomli.loads(src.track(learning/'paths.toml').read_text());manifest=csvrows(src.track(learning/'fresh.csv'));fits=tomli.loads(src.track(learning/'fits/summary.toml').read_text());fit=tomli.loads(src.track(learning/'fits/fresh/result.toml').read_text());checkpoint=src.track(learning/'fits/fresh/diagnostic-policy.jls');assert sha(checkpoint)==MODEL_SHA and len(manifest)==512 and fit['updates']==fits['paired_updates']==800 and fit['exposure']==fits['exposure_per_arm']==51200 and loader['order_seed']==1209001
    ledger=src.track(learning/'fits/updates.csv');env=dict(os.environ,JULIA_DEPOT_PATH='/tmp/juliafun-depot:/home/ubuntu/.julia',JULIA_PKG_OFFLINE='true',JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');cmd=['/home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia','--startup-file=no',str(REPO/'e2e/replay_carla_exposure.jl'),'--ledger',str(ledger),'--output',str(root/'exposure')]
    with (root/'exposure.log').open('w') as f:q=subprocess.run(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=60)
    if q.returncode:raise RuntimeError('exposure ledger replay failed;no coverage analysis')
    exp=tomli.loads(src.track(root/'exposure/proof.toml').read_text());exposures=csvrows(src.track(root/'exposure/exposure.csv'));assert exp['ledger_sha256']==sha(ledger) and exp['logged_hashes_verified']==1600 and len(exposures)==512
    old=base/'carla-identifiability-evidence';new=base/'carla-weather-pair-evidence/run-v2';cachedrows=csvrows(src.track(old/'records.csv'));cache=unique_cache_index(cachedrows);cachedpred=np.fromfile(src.track(old/'inference/fresh-predictions.f32'),np.float32).reshape(2,len(cachedrows),order='F');trainpred=csvrows(src.track(learning/'fits/fresh/train-predictions.csv'));assert len(trainpred)==512;oldproof=tomli.loads(src.track(old/'inference/proof.toml').read_text());modelproof=next(x for x in oldproof['models'] if x['model']=='fresh');oldcontract=json.loads(src.track(old/'contract.json').read_text());newcontract=json.loads(src.track(new/'contract.json').read_text());assert modelproof['unchanged'] and modelproof['parameter_sha256']==fit['final_parameter_sha256'] and oldcontract['inputs'][str(checkpoint)]==MODEL_SHA and newcontract['models_sha256']['fresh']==MODEL_SHA
    dataset_rows=[];catalogs={}
    for name in loader['fresh_data']:
        data=pathlib.Path(name);meta=tomli.loads(src.track(data/'dataset.toml').read_text());frames=csvrows(src.track(data/'frames.csv'));controls=csvrows(src.track(data/'control.csv'));assert len(frames)==len(controls)==meta['samples'];catalogs[data]=json.loads(src.track(data.parent/'catalog.json').read_text());dataset_rows.extend((data,f,c,meta) for f,c in zip(frames,controls))
    records=[];metadata=[];provenance=[];max_prediction_delta=0.;keys=set()
    def native_fields(stage,ep,frame_id,case,catalog,image,speed,expected_hash):
        info,ready,by,previous=src.episode(stage,ep);f=by[frame_id];pixels=tensor(src.track(image));ih=input_hash(pixels,speed,2);assert ih==expected_hash and abs(float(speed)-f['ground_speed'])<1e-5;raw=teacher(case,catalog,info,f,previous[frame_id]);desired=clipped_control(raw);physical=dict(info['vehicle_physics']);physical['wheels']=[{k:v for k,v in w.items() if k!='position'} for w in physical['wheels']];metadata.append(dict(weather=f['weather'],camera=info['actor_camera_attributes'],physics=physical,mount=f['nominal_mount'],settings=info['world_settings']));return f,desired,dict(speed=f['ground_speed'],cte=f['route']['signed_cte'],heading=f['route']['signed_heading'],progress=f['route']['s'],desired_steer=desired[0],curvature=curvature(case,f,previous[frame_id]))
    for slot,(row,stored,exposure) in enumerate(zip(manifest,trainpred,exposures),1):
        assert 1<=int(row['index'])<=len(dataset_rows);source=dataset_rows[int(row['index'])-1];verify_loader_row(row,source);data,frame,control,meta=source;ep=int(frame['episode']);catalog=catalogs[data];case=next(c for c in catalog['cases'] if c['id']==meta['scenario_ids'][ep-1]);assert row['source_case']==case['id'] and row['case']==case.get('training_route_id',case['id']) and row['side']==case['side'] and row['map']==meta['map']==catalog['map'] and int(row['road'])==case.get('road',13) and int(row['command'])==2
        ih=input_hash(tensor(src.track(pathlib.Path(row['file']))),row['speed'],2);assert ih in cache and ih not in keys;keys.add(ih);i=cache[ih];assert cachedrows[i]['image_sha256']==row['tensor_sha256'];f,desired,values=native_fields(data.parent,ep,int(row['source_frame']),case,catalog,pathlib.Path(row['file']),row['speed'],ih);assert abs(desired[0]-float(row['desired_steer']))<1e-6 and abs(desired[1]-desired[2]-float(row['desired_drive']))<1e-6 and all(abs(values[k]-float(row[field]))<1e-5 for k,field in [('cte','cte'),('heading','heading'),('progress','progress')]);assert int(exposure['slot'])==slot and int(exposure['exposure'])==100 and stored['source_index']==row['index'] and all(stored[k]==row[k] for k in ('side','driver','episode'));delta=max(abs(float(cachedpred[0,i])-float(stored['steer_pred'])),abs(float(cachedpred[1,i])-float(stored['drive_pred'])));assert delta<2e-6;max_prediction_delta=max(max_prediction_delta,delta)
        records.append(dict(id=slot,role='reference',side=row['side'],episode=ep,source_stage=str(data.parent),frame=int(row['source_frame']),step=0,cache_index=i,file=row['file'],input_sha256=ih,image_sha256=row['tensor_sha256'],slot=slot,global_source_index=int(row['index']),driver=row['driver'],road=int(row['road']),map=row['map'],source_episode=row['episode'],actual_exposure=100,**values));provenance.append(dict(slot=slot,input_sha256=ih,exposure=100,global_index=int(row['index']),dataset=str(data),case=row['case'],source_case=row['source_case'],driver=row['driver'],episode=row['episode'],side=row['side'],frame=int(row['source_frame']),cache_index=i,cached_vs_postfit_prediction_delta=delta))
    queries=[r for r in json.loads(src.track(oldrun/'records.json').read_text()) if r['role']=='query'];assert len(queries)==40 and not {r['input_sha256'] for r in queries}&keys;newcatalog=json.loads(src.track(new/'catalog.json').read_text())
    for qrow in queries:
        reset=json.loads(src.track(new/f"collection/telemetry/episode{qrow['episode']}/reset.json").read_text());case=next(c for c in newcatalog['cases'] if c['id']==reset['case']);f,desired,values=native_fields(new,qrow['episode'],qrow['frame'],case,newcatalog,pathlib.Path(qrow['file']),qrow['speed'],qrow['input_sha256']);assert all(abs(values[k]-qrow[k])<1e-9 for k in VARIABLES);records.append(dict(qrow,id=len(records)+1,previous_query_id=qrow['id']))
    weather=metadata[0]['weather'];assert len(weather)==14;weather_delta=max(abs(x['weather'][k]-weather[k]) for x in metadata for k in weather);assert weather_delta<=1e-4 and all(all(x[k]==metadata[0][k] for k in ('camera','physics','mount','settings')) for x in metadata)
    write(root/'records.json',records);write(root/'lineage.json',dict(all512_verified=True,unique_actual_inputs=len(keys),exposures_per_frame=100,total_actual_exposure=51200,cache_vs_postfit_max_difference=max_prediction_delta,model_sha256=MODEL_SHA,parameter_sha256=fit['final_parameter_sha256'],source_dataset_total_rows=len(dataset_rows),actual_rows=provenance,weather_max_delta=weather_delta,camera_physics_mount_settings_equal=True,query_inputs_unchanged=True,query_TRAIN_overlap=0));src.track(root/'records.json');src.track(root/'lineage.json');src.track(root/'protocol.json')
    for folder in (old/'inference',new/'replay'):
        for feature in ('predictions','conv3','dense48'):src.track(folder/('fresh-'+feature+'.f32'))
    write(root/'paths.json',dict(reference_cache=str(old/'inference'),query_cache=str(new/'replay'),reference_size=len(cachedrows),query_size=160));src.track(root/'paths.json');sources=list((REPO/'e2e/carla').glob('*.py'))+[REPO/'e2e/replay_carla_exposure.jl',REPO/'docs/CARLA_ACTUAL_TRAIN_SUPPORT.md'];write(root/'contract.json',dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),inputs={str(f):sha(f) for f in sorted(src.files)},sources={str(f.relative_to(REPO)):sha(f) for f in sources},training=0,neural_forwards=0,simulation=0,heldout=0));(root/'contract.sha256').write_text(sha(root/'contract.json')+'\n')
    for f in sources:dst=root/'source'/f.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst)
    print(json.dumps(dict(frozen=True,actualTRAIN=512,queries=40,every_frame_exposure=100,model_and_cache_verified=True,max_prediction_delta=max_prediction_delta,weather_max_delta=weather_delta,neural_forwards=0)))


def describe(root):
    root=pathlib.Path(root);out=root/'full-pool-description.json'
    if out.exists():raise ValueError('new description required')
    rows=json.loads((root/'records.json').read_text());refs={r['id']:r for r in rows if r['role']=='reference'};a=json.loads((root/'analysis.json').read_text());paths=json.loads((root/'paths.json').read_text());pred=np.fromfile(pathlib.Path(paths['reference_cache'])/'fresh-predictions.f32',np.float32).reshape(2,paths['reference_size'],order='F');parts=[]
    for side in ('left','right','straight'):
        rr=[r for r in refs.values() if r['side']==side];parts.append(dict(side=side,actual_optimized_frames=len(rr),episodes=len({(r['source_stage'],r['episode']) for r in rr}),drivers=dict(collections.Counter(r['driver'] for r in rr)),roads=dict(collections.Counter(str(r['road']) for r in rr)),exposure=sum(r['actual_exposure'] for r in rr),TRAIN_MAE=float(np.mean([abs(float(pred[0,r['cache_index']])-r['desired_steer']) for r in rr])),matched_queries=sum(m['matched'] and m['side']==side for m in a['matches']),unique_selected_actual_frames=len({m['chosen']['reference_id'] for m in a['matches'] if m['matched'] and m['side']==side})))
    cases=[]
    for m in a['matches']:
        c=m['chosen'] if m['matched'] else m['closest'];r=refs[c['reference_id']];cases.append(dict(query_id=m['query_id'],episode=m['episode'],side=m['side'],source_frame=m['source_frame'],matched=m['matched'],reference_slot=r['slot'],reference_driver=r['driver'],reference_episode=r['source_episode'],reference_road=r['road'],reference_exposure=r['actual_exposure'],closest_invalid_violations='|'.join(c['violations']),query_abs_error=m.get('query_abs_error',''),reference_abs_error=m.get('reference_abs_error',''),**{'delta_'+k:v for k,v in c['deltas'].items()}))
    with (root/'cases.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
    write(out,dict(actual_optimized_pool=512,pool_parts=parts,actual_exposure=51200,matched_reference_driver_counts=dict(collections.Counter(refs[m['chosen']['reference_id']]['driver'] for m in a['matches'] if m['matched'])),primary=a['primary'],scope='all actualoptimized512audited;straight128hasnoDEVqueries;no newdata or modeloutputs'));print(json.dumps(parts))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',choices=['freeze','run','describe'],required=True);p.add_argument('--base',default='..');p.add_argument('--output',required=True);a=p.parse_args();root=pathlib.Path(a.output).resolve()
    if a.action=='freeze':freeze(pathlib.Path(a.base).resolve(),root)
    elif a.action=='run':match_run(root)
    else:describe(root)
