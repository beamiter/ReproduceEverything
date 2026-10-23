"""Fixed metrics on frozen offline inputs; no fitting or new environment interaction."""
import argparse,collections,csv,hashlib,json,math,pathlib
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from identifiability_audit import tensor,sha,write


def first_persistent(steps,errors,threshold=.05,count=3):
    streak=0
    for i,(step,error) in enumerate(zip(steps,errors)):
        streak=streak+1 if error>threshold and (not i or step==steps[i-1]+1) else int(error>threshold)
        if streak>=count:return step-count+1
    return None


def nearest(query,reference):
    if not len(reference):return None,None
    q=np.asarray(query,np.float64);t=np.asarray(reference,np.float64)
    distance=np.maximum(0,(q*q).sum(1)[:,None]+(t*t).sum(1)[None,:]-2*q@t.T)/q.shape[1]
    ids=distance.argmin(1);return ids,np.sqrt(distance[np.arange(len(q)),ids])


def analyze(root,output):
    root=pathlib.Path(root);output=pathlib.Path(output)
    if output.exists():raise ValueError('new analysis output required')
    contract=json.loads((root/'contract.json').read_text());plan=json.loads((root/'protocol.json').read_text());assert sha(root/'protocol.json')==contract['protocol_sha256']
    for p,h in contract['inputs'].items():assert sha(p)==h,p
    for p,h in contract['sources'].items():assert sha(p)==h,p
    records=list(csv.DictReader((root/'records.csv').open()));n=len(records);proof=tomli.loads((root/'inference/proof.toml').read_text());assert proof['training_updates']==proof['CARLA_resets']==0 and all(m['unchanged'] for m in proof['models'])
    pixels=np.stack([tensor(pathlib.Path(r['file'])).ravel(order='F') for r in records]);labels=np.asarray([float(r['desired_steer']) for r in records]);result=dict(records=n,proof=proof,models={},nearest=[],exact_input_groups=[],metadata={},physical={});details=[];nearest_cases=[]
    byhash=collections.defaultdict(list)
    for i,r in enumerate(records):byhash[r['input_sha256']].append(i)
    for h,ids in byhash.items():
        if len(ids)>1:result['exact_input_groups'].append(dict(hash=h,records=len(ids),steer_target_range=float(np.ptp(labels[ids])),drive_target_range=float(np.ptp([float(records[i]['desired_drive']) for i in ids]))))
    result['exact_input_conflicts']=sum(max(g['steer_target_range'],g['drive_target_range'])>plan['exact_collision_target_tolerance'] for g in result['exact_input_groups'])
    original_groups=collections.defaultdict(list)
    for path in contract['inputs']:
        p=pathlib.Path(path)
        if p.name in ('control.csv','fresh.csv') and p.parent.name in ('learning','center-learning-v2'):
            for r in csv.DictReader(p.open()):
                context=np.zeros(4,np.float32);context[0]=np.float32(r['speed'])/np.float32(8);context[int(r['command'])]=1
                # The RGB hash is already checked against the actual tensor in freeze.
                original_groups[(r['tensor_sha256'],context.tobytes())].append([float(r['desired_steer']),float(r['desired_drive'])])
    result['original_manifest_rows']=sum(map(len,original_groups.values()));result['original_manifest_exact_conflicts']=sum(float(np.ptp(v,axis=0).max())>1e-5 for v in original_groups.values())
    for model in contract['models']:
        pred=np.fromfile(root/f'inference/{model}-predictions.f32',np.float32).reshape((2,n),order='F');conv=np.fromfile(root/f'inference/{model}-conv3.f32',np.float32).reshape((640,n),order='F').T;dense=np.fromfile(root/f'inference/{model}-dense48.f32',np.float32).reshape((48,n),order='F').T;nav=np.fromfile(root/f'inference/{model}-navigation.f32',np.float32).reshape((2,n,2),order='F');summaries=[];episodes=[]
        actual_group={'original12':'old_success_DEV','control':'control_DEV','fresh':'fresh_DEV'}[model];online=[i for i,r in enumerate(records) if r['group']==actual_group];maximum=max(max(abs(pred[0,i]-float(records[i]['online_steer'])),abs(pred[1,i]-float(records[i]['online_drive']))) for i in online);assert maximum<2e-6
        for group in sorted({r['group'] for r in records}):
            for kind in ('left','right','straight'):
                ids=[i for i,r in enumerate(records) if r['group']==group and r['kind']==kind and (group!='TRAIN' or model in r['reference'].split('|'))]
                if not ids:continue
                error=pred[0,ids]-labels[ids];target=labels[ids];opposite=(np.abs(target)>.02)&(target*pred[0,ids]<0)&(np.abs(pred[0,ids])>.05)
                summaries.append(dict(group=group,kind=kind,samples=len(ids),episodes=len({(records[i]['stage'],records[i]['episode']) for i in ids}),target_mean=float(np.mean(target)),target_min=float(min(target)),target_max=float(max(target)),prediction_mean=float(np.mean(pred[0,ids])),steer_MAE=float(np.mean(np.abs(error))),steer_max=float(np.max(np.abs(error))),drive_MAE=float(np.mean([abs(pred[1,i]-float(records[i]['desired_drive'])) for i in ids])),obvious_opposite=int(opposite.sum()),mean_speed=float(np.mean([float(records[i]['speed']) for i in ids])),s_range=[min(float(records[i]['s']) for i in ids),max(float(records[i]['s']) for i in ids)]))
        groups=collections.defaultdict(list)
        for i,r in enumerate(records):
            if r['group']==actual_group:groups[(r['stage'],r['episode'])].append(i)
        for (stage,ep),ids in groups.items():
            ids.sort(key=lambda i:int(records[i]['step']));errors=[abs(pred[0,i]-labels[i]) for i in ids];onset=first_persistent([int(records[i]['step']) for i in ids],errors)
            episodes.append(dict(case=records[ids[0]]['case'],episode=int(ep),kind=records[ids[0]]['kind'],early_count=len(ids),first_3consecutive_error_gt05=onset,first_target=float(labels[ids[0]]),first_prediction=float(pred[0,ids[0]]),first_error=float(errors[0]),max_abs_cte=max(abs(float(records[i]['cte'])) for i in ids),max_abs_heading=max(abs(float(records[i]['heading'])) for i in ids)))
            for i in ids:details.append(dict(model=model,id=int(records[i]['id']),case=records[i]['case'],episode=ep,step=records[i]['step'],speed=records[i]['speed'],target=float(labels[i]),prediction=float(pred[0,i]),error=float(pred[0,i]-labels[i]),limited_target=float(records[i]['teacher_limited_steer']),actual_previous=float(records[i]['previous_actual']),cte=records[i]['cte'],heading=records[i]['heading']))
        selected=[i for i,r in enumerate(records) if r['counterfactual']=='1'];delta=np.abs(nav[:,selected,:]-pred[:,selected,None]);navigation=dict(frames=len(selected),commands_observed=[2],counterfactual_commands=[1,3],steer_max_change=float(delta[0].max()),steer_mean_abs_change=float(delta[0].mean()),drive_max_change=float(delta[1].max()),limitations='unsupported command inputs;output sensitivity does not validate semantic route conditioning or teacher compatibility')
        result['models'][model]=dict(summary=summaries,early_episodes=episodes,online_replay_max_difference=float(maximum),navigation=navigation)
        for group in sorted({r['group'] for r in records if r['group']!='TRAIN'}):
            for kind in ('left','right','straight'):
                qids=[i for i,r in enumerate(records) if r['group']==group and r['kind']==kind];tids=[i for i,r in enumerate(records) if r['group']=='TRAIN' and r['kind']==kind and model in r['reference'].split('|')]
                if not qids:continue
                for space,values in [('RGB',pixels),('conv3',conv),('dense48',dense)]:
                    nn,dist=nearest(values[qids],values[tids]);item=dict(model=model,group=group,kind=kind,space=space,queries=len(qids),reference_images=len(tids))
                    if nn is None:item['no_same_kind_TRAIN_support']=True
                    else:
                        neighbors=[tids[j] for j in nn];diff=np.abs(labels[qids]-labels[neighbors]);item.update(distance_median=float(np.median(dist)),distance_max=float(max(dist)),target_gap_MAE=float(np.mean(diff)),opposite_target_neighbors=int(((labels[qids]*labels[neighbors]<0)&(np.abs(labels[qids])>.02)&(np.abs(labels[neighbors])>.02)).sum()),neighbor_episodes=len({(records[i]['stage'],records[i]['episode']) for i in neighbors}))
                        for q,t,d in zip(qids,neighbors,dist):nearest_cases.append(dict(model=model,group=group,kind=kind,space=space,query_id=q+1,neighbor_id=t+1,distance=float(d),query_target=float(labels[q]),neighbor_target=float(labels[t]),target_gap=float(abs(labels[q]-labels[t]))))
                    result['nearest'].append(item)
    metadata=json.loads((root/'metadata.json').read_text());first=next(iter(metadata.values()));result['metadata']=dict(episodes=len(metadata),same_camera=all(v['camera']==first['camera'] for v in metadata.values()),same_physics_excluding_world_wheel_positions=all(v['physics']==first['physics'] for v in metadata.values()),same_world_settings=all(v['settings']==first['settings'] for v in metadata.values()),same_nominal_mount=all(v['mounts']==first['mounts'] for v in metadata.values()),warmup_counts=sorted({v['warmup'] for v in metadata.values()}),max_weather_difference=max(abs(v['weather'][k]-first['weather'][k]) for v in metadata.values() for k in first['weather']),initial_actual_range=[min(v['initial_actual'][0] for v in metadata.values()),max(v['initial_actual'][0] for v in metadata.values())],label_reconstruction_max=contract['label_max_difference'],actual_history_alignment_max=contract['initial_history_max_difference'])
    result['weather_inherited_fields']={k:sorted({v['weather'][k] for v in metadata.values()}) for k in first['weather'] if len({v['weather'][k] for v in metadata.values()})>1}
    result['teacher_rate_limit_difference_count']=sum(abs(float(r['desired_steer'])-float(r['teacher_limited_steer']))>1e-6 for r in records)
    result['limits']=['used development diagnostics,not new test','nearest images/features are approximate and correlated;distance or target gap is not unique causal evidence','no exact input conflict does not prove sufficient observability','history absent from policy but static desired label excludes previous-actuator rate limit;actual actuation still stateful','no learned navigation choice claim:actual command always2 on nonbranching lane-follow routes','old frozen results and models not changed']
    write(output,result)
    with output.with_suffix('.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    with output.with_name(output.stem+'-nearest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(nearest_cases[0]));w.writeheader();w.writerows(nearest_cases)
    print(json.dumps(dict(exact_conflicts=result['exact_input_conflicts'],metadata=result['metadata'],replay={m:v['online_replay_max_difference'] for m,v in result['models'].items()})))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args();analyze(a.root,a.output)
