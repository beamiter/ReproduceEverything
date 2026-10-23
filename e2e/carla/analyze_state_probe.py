"""Audit native probe telemetry and predeclared episode-level shadow hypotheses."""
import argparse,collections,csv,hashlib,json,math,pathlib
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from sidecar import clipped_control,bounded_control
from train_support import weather
def read(path):
    with pathlib.Path(path).open() as stream:return list(csv.DictReader(stream))
def triple(row,prefix):return tuple(float(row[prefix+k]) for k in ('steer','throttle','brake'))
def state_hit(row,case,p):
    return int(row['step'])<=p['first_teacher_steps'] and all(bounds[0]<=float(row[k])<=bounds[1] for k,bounds in [('speed',p['speed']),('cte',p['cte']),('route_s',p['progress'][case['probe_stage']]),('heading',p['heading'][case['probe_heading']])])
def longest_run(rows,active):
    best=current=0;last=None
    for r in rows:
        frame=int(r['source_frame']);on=active(r)
        current=(current+1 if last is not None and frame==last+1 else 1) if on else 0
        best=max(best,current);last=frame
    return best
def decision(episodes,arm,p):
    selected=[e for e in episodes if e['stage']=='late' and e['heading_group']=='negative']
    if len(selected)!=3 or any(e['primary_qualified']<p['min_qualified_per_episode'] for e in selected):return 'insufficient_target_coverage'
    if all(e['models'][arm]['max_primary_obvious_run']>=p['min_consecutive_obvious'] for e in selected):return 'supports_local_fixed_weather_observation'
    if all(e['models'][arm]['primary_positive']==0 for e in selected):return 'counterevidence_to_uniform_positive_prediction'
    return 'mixed'

def audit(root,prepared_run=False):
    root=pathlib.Path(root);plan=json.loads((root/'contract.json').read_text());catalog=json.loads((root/'catalog.json').read_text());cases={c['id']:c for c in catalog['cases']};collection=root/'collection';meta=tomli.loads((collection/'summary.toml').read_text());ledger=read(collection/'ledger.csv');shadows=read(collection/'shadows.csv');assert len(ledger)==len(shadows)==meta['source_observations']<=(1200 if prepared_run else 1188) and len(meta['results'])==12 and meta['split']=='hypothesis_development_diagnostic' and not meta['model_driving']
    reports=[];prepared={};allids=set();captures=0;weather_max=0.;mount_max=0.;reference_weather=None;camera_attrs=[];physics=[];source_rows=[]
    for ep,result in enumerate(meta['results'],1):
        assert result['case']==plan['case_ids'][ep-1] and result['seed']==plan['seeds'][ep-1]
        case=cases[result['case']];folder=collection/'telemetry'/('episode'+str(ep));frames=[json.loads(x) for x in (folder/'frames.jsonl').read_text().splitlines()];info=json.loads((folder/'episode.json').read_text());launch=json.loads((folder/('ready.json' if prepared_run else 'launch.json')).read_text());byframe={f['frame']:f for f in frames};rows=[r for r in ledger if int(r['episode'])==ep];sr=[r for r in shadows if int(r['episode'])==ep];n=len(rows)
        prep=launch['preparation_ticks'] if prepared_run else (1 if 'prepared_frame' in launch else 0)
        assert n==result['teacher_steps']<=(100 if prepared_run else 99) and len(frames)==28+prep+n and sum(f['phase']=='warmup' for f in frames)==28;captures+=len(frames)
        if prepared_run:
            assert prep<=32 and result['preparation_ready']==launch['ready'] and (launch['ready'] or n==0)
            from ready_gate import ReadyGate,readiness_failures
            gate=ReadyGate(32);prep_rows=[json.loads(x) for x in (folder/'preparation.jsonl').read_text().splitlines()]
            assert len(prep_rows)==prep
            for i,p in enumerate(prep_rows):
                assert p['tick']==i+1 and p['source']['frame']==frames[27+i]['frame'] and p['measured']['frame']==frames[28+i]['frame']
                native=frames[28+i];pose=native['vehicle_pose'];state=dict(native['route'],speed=native['ground_speed'],z=pose['location'][2],pitch=pose['rotation_deg'][0],roll=pose['rotation_deg'][2],frame=native['frame'],timestamp=native['image_timestamp'])
                assert state==p['measured']
                failures=readiness_failures(state,case,launch['settled']);gate.observe(state['frame'],failures,p['phase']=='verify')
                assert failures==p['failures'] and gate.ready==p['ready'] and gate.streak==p['consecutive_ready']
            assert gate.ready==launch['ready'] and (not n or rows[0]['source_frame']==str(gate.frame))
        assert sum(f['phase']=='control' for f in frames)==n and sum(f['phase'].startswith('prepare') for f in frames)==prep and max(f['action_index'] for f in frames)<=100
        ids={f['vehicle_id'] for f in frames}|{f['sensor_id'] for f in frames};assert len(ids)==2 and not ids&allids;allids|=ids
        attrs=info['actor_camera_attributes'];assert float(attrs['image_size_x'])==64 and float(attrs['image_size_y'])==40 and float(attrs['fov'])==90 and float(attrs['sensor_tick'])==0 and info['profile']=='baseline';camera_attrs.append(attrs)
        intrinsic=dict(info['vehicle_physics']);intrinsic['wheels']=[{k:v for k,v in w.items() if k!='position'} for w in intrinsic['wheels']];physics.append(intrinsic)
        for f in frames:
            raw=(folder/f['raw_file']).read_bytes();rgb=(folder/f['rgb_file']).read_bytes();assert len(raw)==10240 and len(rgb)==7680
            assert hashlib.sha256(raw).hexdigest()==f['raw_bgra_sha256'] and hashlib.sha256(rgb).hexdigest()==f['decoded_rgb_sha256'];assert np.frombuffer(raw,np.uint8).reshape(40,64,4)[:,:,:3][:,:,::-1].copy().tobytes()==rgb
            assert f['frame']==f['world_frame'] and abs(f['image_timestamp']-f['world_elapsed'])<1e-6 and abs(f['world_delta']-.05)<1e-6 and not f['external_dynamic_actors']
            if reference_weather is None:reference_weather=f['weather']
            weather_max=max(weather_max,max(abs(f['weather'][k]-v) for k,v in reference_weather.items()))
            mount_max=max(mount_max,float(np.max(np.abs(np.asarray(f['vehicle_pose']['matrix'])@np.asarray(f['nominal_mount']['matrix'])-np.asarray(f['measurement_camera_pose']['matrix'])))))
            if f['phase']=='warmup':assert f['applied_before_capture']==[0.,0.,1.]
        start=byframe[launch['final']['frame'] if prepared_run else launch.get('prepared_frame',frames[-1]['frame'])]
        prior=start['applied_before_capture'][0] if prepared_run else 0.;last=None
        for row,shadow in zip(rows,sr):
            assert all(row[k]==shadow[k] for k in ('episode','case','step','source_frame','source_sha256')) and row['case']==result['case'] and int(row['command'])==2
            s=byframe[int(row['source_frame'])];t=byframe[int(row['target_frame'])];assert t['frame']==s['frame']+1 and (last is None or s['frame']==last);last=t['frame']
            assert abs(float(row['source_time'])-s['image_timestamp'])<1e-6 and abs(float(row['target_time'])-t['image_timestamp'])<1e-6 and abs(t['image_timestamp']-s['image_timestamp']-.05)<1e-5
            raw=triple(row,'raw_');desired=triple(row,'desired_');recommended=triple(row,'recommended_');executed=triple(row,'executed_');previous=float(row['previous_actual']);assert abs(previous-prior)<1e-6;prior=executed[0]
            for a,b in [(desired,clipped_control(raw)),(recommended,bounded_control(raw,previous,.05)),(executed,recommended),(executed,t['applied_before_capture'])]:assert max(abs(x-y) for x,y in zip(a,b))<1e-5
            rgb=(folder/s['rgb_file']).read_bytes();tensor=(np.frombuffer(rgb,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F');assert hashlib.sha256(tensor).hexdigest()==row['source_sha256']
            context=np.asarray([np.float32(row['speed'])/np.float32(8),0,1,0],np.float32).tobytes();assert hashlib.sha256(tensor+context).hexdigest()==shadow['policy_input_sha256']
            for k,field in [('speed','ground_speed'),('route_s','s'),('cte','signed_cte'),('heading','signed_heading')]:assert abs(float(row[k])-(s[field] if field=='ground_speed' else s['route'][field]))<1e-5
            row.update({k:shadow[k] for k in ['old_steer','new_steer','old_latency_ms','new_latency_ms']});source_rows.append(row)
        if ep<12:assert not json.loads((folder/'reset-cleanup.json').read_text())['remaining']
        prepared[result['case']]=start
        primary=[r for r in rows if state_hit(r,case,plan['primary']) and float(r['desired_steer'])<plan['primary']['desired_steer_lt']]
        models={}
        for arm,prefix in [('old_two','old'),('new_six','new')]:
            predict=lambda r:float(r[prefix+'_steer']);qual=lambda r:state_hit(r,case,plan['primary']) and float(r['desired_steer'])<-.02
            errors=[abs(predict(r)-float(r['desired_steer'])) for r in primary];run=longest_run(rows,lambda r:qual(r) and predict(r)>.05)
            allnegative=[r for r in rows if float(r['desired_steer'])<-.02]
            models[arm]=dict(primary_positive=sum(predict(r)>0 for r in primary),primary_obvious_positive=sum(predict(r)>.05 for r in primary),primary_mae=sum(errors)/len(errors) if errors else None,primary_max=max(errors) if errors else None,max_primary_obvious_run=run,max_primary_run_span_seconds=max(0,run-1)*.05,all_negative_frames=len(allnegative),all_negative_positive=sum(predict(r)>0 for r in allnegative),all_negative_obvious=sum(predict(r)>.05 for r in allnegative),latency_ms_all={'first':float(rows[0][prefix+'_latency_ms']) if rows else None,'median':float(np.median([float(r[prefix+'_latency_ms']) for r in rows])) if rows else None,'p95':float(np.quantile([float(r[prefix+'_latency_ms']) for r in rows],.95)) if rows else None})
        reports.append(dict(episode=ep,case=result['case'],seed=result['seed'],block=case['probe_block'],stage=case['probe_stage'],heading_group=case['probe_heading'],teacher_steps=n,post_warmup_actions=n+prep,captures=len(frames),initial_measured={'s':start['route']['s'],'cte':start['route']['signed_cte'],'heading':start['route']['signed_heading'],'speed':start['ground_speed']},primary_state_frames=sum(state_hit(r,case,plan['primary']) for r in rows),primary_qualified=len(primary),no_negative_target_hit=len(primary)==0,models=models,driver_result=result))
    assert captures<=(1920 if prepared_run else 1536) and weather_max<=1e-4 and mount_max<1e-3 and all(x==camera_attrs[0] for x in camera_attrs) and all(x==physics[0] for x in physics)
    expected=weather(321012);expected_delta=max(abs(reference_weather[{'sun_altitude':'sun_altitude_angle','sun_azimuth':'sun_azimuth_angle'}.get(k,k)]-v) for k,v in expected.items());assert expected_delta<1e-4
    pairs=[]
    for block in 'abc':
        for kind,levels,fixed in [('stage',('early','late'),'probe_heading'),('heading',('nonnegative','negative'),'probe_stage')]:
            values=('negative','nonnegative') if kind=='stage' else ('early','late')
            for value in values:
                a,b=[next(c for c in catalog['cases'] if c['probe_block']==block and c[fixed]==value and c['probe_'+kind]==level) for level in levels];fa,fb=prepared[a['id']],prepared[b['id']];ra,rb=fa['route'],fb['route']
                differences=dict(speed=abs(fa['ground_speed']-fb['ground_speed']),cte=abs(ra['signed_cte']-rb['signed_cte']),progress=abs(ra['s']-rb['s']),heading_deg=abs(math.degrees(ra['signed_heading']-rb['signed_heading'])),pitch_deg=abs(fa['vehicle_pose']['rotation_deg'][0]-fb['vehicle_pose']['rotation_deg'][0]),roll_deg=abs(fa['vehicle_pose']['rotation_deg'][2]-fb['vehicle_pose']['rotation_deg'][2]),z=abs(fa['vehicle_pose']['location'][2]-fb['vehicle_pose']['location'][2]),world_position_distance=float(np.linalg.norm(np.asarray(fa['vehicle_pose']['location'])-np.asarray(fb['vehicle_pose']['location']))))
                passed=differences['speed']<=.15 and differences['cte']<=.06 and differences['pitch_deg']<=.5 and differences['roll_deg']<=.5 and differences['z']<=.02 and (differences['heading_deg']<=1.5 if kind=='stage' else differences['progress']<=.25)
                if prepared_run:passed=passed and all(next(r for r in meta['results'] if r['case']==c['id'])['preparation_ready'] for c in (a,b))
                pairs.append(dict(block=block,contrast=kind,fixed_level=value,cases=[a['id'],b['id']],initial_differences=differences,nuisance_gate=passed,intended='different route location/curvature' if kind=='stage' else 'asymmetric assigned yaw -3/+5deg'))
    cleanup=json.loads((collection/'telemetry/session-cleanup.json').read_text());assert cleanup['resets']==12 and cleanup['actors_remaining']==0 and cleanup['settings_restored'] and cleanup['weather_restored']
    result=dict(episodes=reports,pairs=pairs,decisions={arm:decision(reports,arm,plan['primary']) for arm in ['old_two','new_six']},counts={'resets':12,'source_observations':len(ledger),'online_model_forwards':2*len(ledger),'camera_captures':captures,'warmup_captures':336,'preparation_steps':sum(e['post_warmup_actions']-e['teacher_steps'] for e in reports),'teacher_steps':len(ledger)},weather={'all_measured_numeric_fields_max_delta':weather_max,'expected_recipe_max_delta':expected_delta,'measured':reference_weather},camera_mount_max_delta=mount_max,all_native_checks_passed=True,camera_physics_equal=True,cleanup=cleanup,model_driving=False,split='hypothesis_development_diagnostic',training=0,heldout=0)
    (root/'native-analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'counts':result['counts'],'decisions':result['decisions'],'nuisance_pairs_passed':sum(p['nuisance_gate'] for p in pairs),'native_checks':True}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--prepared',action='store_true');a=p.parse_args();audit(a.run,a.prepared)
