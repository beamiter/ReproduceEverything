"""Audit real RGB->Julia action->native feedback, then score ALL24 policy trials."""
import argparse,csv,hashlib,json,math,pathlib
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from ready_gate import ReadyGate,readiness_failures
from sidecar import bounded_control


def tensor(rgb):
    return (np.frombuffer(rgb,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F')


def audit(root):
    root=pathlib.Path(root);plan=json.loads((root/'contract.json').read_text());catalog={c['id']:c for c in json.loads((root/'catalog.json').read_text())['cases']};collection=root/'collection'
    meta=tomli.loads((collection/'summary.toml').read_text());rows=list(csv.DictReader((collection/'trace.csv').open()));results=meta['results'];count=plan['max_resets'];assert len(results)==count and len(rows)==meta['source_observations']<=plan.get('max_source_observations',4800)
    captures=prep_ticks=forwards=0;reference_weather=None;weather_delta=mount_delta=0.;allids=set();paired={};attrs=[];physics=[]
    for ep,(result,expected) in enumerate(zip(results,plan['episodes']),1):
        assert result['episode']==ep and all(result[k]==expected[k] for k in ('case','side','condition','mode','seed'))
        folder=collection/'telemetry'/('episode'+str(ep));frames=list(map(json.loads,(folder/'frames.jsonl').read_text().splitlines()));preps=list(map(json.loads,(folder/'preparation.jsonl').read_text().splitlines()));ready=json.loads((folder/'ready.json').read_text());info=json.loads((folder/'episode.json').read_text());trace=[r for r in rows if int(r['episode'])==ep];byframe={f['frame']:f for f in frames};case=catalog[result['case']]
        assert len(trace)==result['steps']<=200 and len(preps)==ready['preparation_ticks']<=32 and len(frames)==28+len(preps)+len(trace)
        assert sum(f['phase']=='warmup' for f in frames)==28 and sum(f['phase']=='control' for f in frames)==len(trace)
        assert ready['ready']==result['ready'] and (ready['ready'] or not trace) and not ready['teacher_queries_in_main']
        ids={f['vehicle_id'] for f in frames}|{f['sensor_id'] for f in frames};assert len(ids)==2 and not ids&allids;allids|=ids
        gate=ReadyGate(32)
        for i,p in enumerate(preps):
            f=frames[28+i];pose=f['vehicle_pose'];state=dict(f['route'],speed=f['ground_speed'],z=pose['location'][2],pitch=pose['rotation_deg'][0],roll=pose['rotation_deg'][2],frame=f['frame'],timestamp=f['image_timestamp'])
            if case.get('readiness_profile')=='center':state.update(footprint=f['initialization_footprint'],footprint_lane_ok=f['initialization_footprint']['inside_expected_lane'])
            assert p['tick']==i+1 and p['source']['frame']==frames[27+i]['frame'] and state==p['measured']
            fail=readiness_failures(state,case,ready['settled']);gate.observe(f['frame'],fail,p['phase']=='verify');assert gate.ready==p['ready'] and fail==p['failures']
        assert gate.ready==ready['ready']
        paired[(result['case'],result['seed'],result['mode'])]=ready['final']
        for i,f in enumerate(frames):
            raw=(folder/f['raw_file']).read_bytes();rgb=(folder/f['rgb_file']).read_bytes();assert len(raw)==10240 and len(rgb)==7680
            assert hashlib.sha256(raw).hexdigest()==f['raw_bgra_sha256'] and hashlib.sha256(rgb).hexdigest()==f['decoded_rgb_sha256'];assert np.frombuffer(raw,np.uint8).reshape(40,64,4)[:,:,:3][:,:,::-1].copy().tobytes()==rgb
            assert f['frame']==f['world_frame'] and abs(f['image_timestamp']-f['world_elapsed'])<1e-6 and abs(f['world_delta']-.05)<1e-6 and not f['external_dynamic_actors']
            if i:assert f['frame']==frames[i-1]['frame']+1
            if reference_weather is None:reference_weather=f['weather']
            weather_delta=max(weather_delta,max(abs(f['weather'][k]-v) for k,v in reference_weather.items()))
            mount_delta=max(mount_delta,float(np.max(np.abs(np.asarray(f['vehicle_pose']['matrix'])@np.asarray(f['nominal_mount']['matrix'])-np.asarray(f['measurement_camera_pose']['matrix'])))))
            assert abs(math.hypot(*f['vehicle_velocity'][:2])-f['ground_speed'])<1e-9
        previous=frames[27+len(preps)]['applied_before_capture'][0];last=ready['final']['frame'];frozen_hash=hashlib.sha256(tensor((folder/byframe[last]['rgb_file']).read_bytes())).hexdigest()
        for step,r in enumerate(trace,1):
            s=byframe[int(r['source_frame'])];t=byframe[int(r['target_frame'])];assert int(r['step'])==step and s['frame']==last and t['frame']==last+1;last=t['frame']
            assert t['action_index']==step and t['phase']=='control'
            assert abs(float(r['source_time'])-s['image_timestamp'])<1e-6 and abs(float(r['target_time'])-t['image_timestamp'])<1e-6
            requested=[float(r['requested_'+k]) for k in ('steer','throttle','brake')];applied=[float(r['applied_'+k]) for k in ('steer','throttle','brake')]
            assert max(abs(a-b) for a,b in zip(applied,bounded_control(requested,previous,.05)))<1e-6 and max(abs(a-b) for a,b in zip(applied,t['applied_before_capture']))<1e-6;previous=applied[0]
            source=tensor((folder/s['rgb_file']).read_bytes());assert hashlib.sha256(source).hexdigest()==r['source_sha256']
            learned=result['mode'] in ('normal','black','frozen','shuffle','governor');assert int(r['model_forward'])==int(learned)
            if learned:
                actual=(collection/r['input_file']).read_bytes();assert len(actual)==30720 and hashlib.sha256(actual).hexdigest()==r['policy_sha256'];pixels=np.frombuffer(actual,np.float32);assert np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1
                if result['mode'] in ('normal','governor'):assert actual==source
                elif result['mode']=='black':assert not pixels.any()
                elif result['mode']=='frozen':assert r['policy_sha256']==frozen_hash
                else:assert np.array_equal(np.sort(pixels),np.sort(np.frombuffer(source,np.float32))) and actual!=source
                c=np.zeros(3,np.float32);c[int(r['command'])-1]=1;context=np.asarray([np.float32(r['speed'])/np.float32(8)],np.float32).tobytes()+c.tobytes();assert hashlib.sha256(actual+context).hexdigest()==r['policy_input_sha256']
                steer,drive=float(r['raw_steer']),float(r['raw_drive'])
                if result['mode']=='governor':
                    assert plan.get('allow_speed_governor') is True
                    drive=.7*(3.-float(r['speed']))
                expected_control=[max(-.7,min(.7,steer)),max(0.,min(.6,drive)),max(0.,min(1.,-drive))];assert max(abs(a-b) for a,b in zip(requested,expected_control))<1e-6;forwards+=1
            else:
                expected_control=[0.,.2,0.] if result['mode']=='fixed' else [0.,max(0.,min(.6,.7*(3.-float(r['speed'])))),max(0.,min(1.,.7*(float(r['speed'])-3.)))];assert max(abs(a-b) for a,b in zip(requested,expected_control))<1e-6
            assert abs(float(r['speed'])-s['ground_speed'])<1e-5 and int(r['command'])==case['command']
            for key,field in [('source_s','s'),('source_cte','signed_cte'),('source_heading','signed_heading')]:assert abs(float(r[key])-s['route'][field])<1e-5
        if result['success']:
            f=frames[-1];v=f['route'];e=plan['evaluation'];assert result['ready'] and v['terminal']==1 and v['s']>=case['goal_s']-e['goal_margin_m'] and v['goal_distance']<=e['goal_radius_m'] and abs(v['signed_cte'])<=e['goal_cte_m'] and abs(v['signed_heading'])<=math.radians(e['goal_heading_deg']) and v['recovery_time']>=0 and not result['collisions'] and not result['lane_invasions']
        if ep<count:assert not json.loads((folder/'reset-cleanup.json').read_text())['remaining']
        attrs.append(info['actor_camera_attributes']);physical=dict(info['vehicle_physics']);physical['wheels']=[{k:v for k,v in w.items() if k!='position'} for w in physical['wheels']];physics.append(physical)
        captures+=len(frames);prep_ticks+=len(preps)
    assert weather_delta<=1e-4 and mount_delta<1e-3 and all(a==attrs[0] for a in attrs) and all(p==physics[0] for p in physics) and forwards==meta['online_model_forwards']<=plan.get('max_online_model_forwards',3200) and captures<=plan.get('max_camera_captures',6240)
    cleanup=json.loads((collection/'telemetry/session-cleanup.json').read_text());assert cleanup==dict(resets=count,actors_remaining=0,settings_restored=True,weather_restored=True)
    pairs=[]
    for case in catalog:
        for seed in sorted({r['seed'] for r in results if r['case']==case and r['mode']=='normal'}):
            a=paired[(case,seed,'normal')]
            for mode in ('black','frozen','shuffle','speed_only','fixed','governor'):
                if (case,seed,mode) not in paired:continue
                b=paired[(case,seed,mode)];d={k:abs(a[k]-b[k]) for k in ('speed','s','signed_cte','signed_heading','z','pitch','roll')};passed=d['speed']<=.15 and d['s']<=.25 and d['signed_cte']<=.06 and d['signed_heading']<=math.radians(1.5) and d['z']<=.02 and d['pitch']<=.5 and d['roll']<=.5
                pairs.append(dict(case=case,seed=seed,mode=mode,delta=d,passed=passed))
    summary=[]
    for side in ('left','right','straight'):
        for mode in ('normal','black','frozen','shuffle','speed_only','fixed','governor'):
            rs=[r for r in results if r['side']==side and r['mode']==mode]
            if not rs:continue
            summary.append(dict(side=side,mode=mode,successes=sum(r['success'] for r in rs),episodes=len(rs),ready=sum(r['ready'] for r in rs),collisions=sum(r['collisions']>0 for r in rs),lane_invasions=sum(r['lane_invasions']>0 for r in rs),safety_failures=sum(r['terminal'] in (2,3,4) for r in rs),timeouts=sum(r['timeout'] for r in rs),mean_route_completion=float(np.mean([r['route_completion'] for r in rs])),max_cte=max(r['max_cte'] for r in rs),max_heading=max(r['max_heading'] for r in rs)))
    normal=[r for r in results if r['mode']=='normal'];accepted=all(r['success'] for r in normal) and all(p['passed'] for p in pairs)
    kind=plan.get('evaluation_kind','pilot');visual_gate=None
    if kind not in ('screen','test'):
        visual_gate=True
        for side in ('left','right'):
            table={s['mode']:s for s in summary if s['side']==side};visual_gate=visual_gate and table['normal']['mean_route_completion']>=max(table['speed_only']['mean_route_completion'],table['fixed']['mean_route_completion'])+.20
            if kind in ('visual','multiroad_visual'):visual_gate=visual_gate and all(table[m]['successes']<=(0 if kind=='multiroad_visual' else 1) for m in ('black','frozen','shuffle'))
        if kind=='pilot':
            for mode in ('black','frozen','shuffle'):visual_gate=visual_gate and sum(r['success'] for r in results if r['mode']==mode)<=2
        accepted=accepted and visual_gate
    status=('development_gate_passed' if accepted else 'development_gate_failed') if kind=='pilot' else ('gate_passed' if accepted else 'gate_failed')
    report=dict(status=status,accepted=accepted,summary=summary,episodes=results,pairs=pairs,counts=dict(resets=count,ready=sum(r['ready'] for r in results),main_steps=len(rows),online_model_forwards=forwards,camera_captures=captures,preparation_ticks=prep_ticks),all_native_checks_passed=True,weather_max_delta=weather_delta,camera_mount_max_delta=mount_delta,cleanup=cleanup,main_teacher_actions=0,training=0,heldout=int(kind=='test'),evaluation_kind=kind,visual_gate=visual_gate,limits=plan.get('limitations','knownTRAIN roads;development pilot,not generalization'))
    (root/'native-analysis.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ('status','counts','summary')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();audit(a.run)
