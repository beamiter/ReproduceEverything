#!/usr/bin/env python3
"""Four actual CARLA camera faults,brake-only observations,explicit reset recovery."""
import argparse,json,pathlib,queue,shutil,sys,signal,math,hashlib
from state_probe_experiment import REPO,digest,write_json
from ready_experiment import verified_contract
from safety_event_experiment import run
from multiroad_catalog import build


def freeze(root,base,client):
    if root.exists():raise ValueError('new output required')
    root.mkdir(parents=True);ref=base/'carla-ready-evidence/center-train-v3/catalog.json';inventory=base/'carla-road-evidence/Town01-tail-inventory.json';catalog=build(json.loads(inventory.read_text()),json.loads(ref.read_text()),[22],'fault');write_json(root/'catalog.json',catalog)
    case={c['lane']:c['id'] for c in catalog['cases']};trials=[dict(fault=f,case=case[lane],seed=1301101+i,recovery_seed=1302101+i) for i,(f,lane) in enumerate([('missing',-1),('stale',1),('missing',1),('stale',-1)])]
    prior=sum(p.stat().st_size for folder in ('carla-ready-evidence','carla-unseen-evidence') for p in (base/folder).rglob('*') if p.is_file())+20*1024**2
    sources=list((REPO/'e2e/carla').glob('*.py'))+[REPO/'docs/CARLA_PHYSICAL_FAULTS.md'];inputs=[ref,inventory,root/'catalog.json']
    plan=dict(base_sha='c438424f5f612b19d81408bfaded653ef20a22aa',trials=trials,max_resets=8,max_faults=4,max_preparation_ticks=32,max_brake_observation_ticks=30,stop_horizontal_mps=.05,stop_total_mps=.07,stop_streak=3,max_stopping_path_m=3.,
        intervention='after real world tick,consume+retain actual matched sensor image,then inject empty queue or prior real camera image into existing matcher;no fakeRGB/no model runs',
        braking='capture failure invokes existing full brake;only physics/sensor observations untilstop,allpolicycommands blocked;reset is explicit recovery,one bounded constant control afterwards',
        acceptance='all4ready,brakesubmissionrecord,actual speed fall to thresholds for3ticks<=30ticks and<=3m,no collision/lane;faultlocked without advancement until explicitRESET;recoveryready+boundedfeedback',
        client=str(client),map='Town01',container='juliafun-carla-physical-faults-20261023',max_new_bytes=2147483648,min_free_bytes=16106127360,prior_accounted_bytes=prior,training=0,policy_forwards=0,heldout=0,
        inputs={str(p):digest(p) for p in inputs},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print('Frozen4faults+4explicitrecoveryresets,<=32prep+30brakeobservations,no model/training',flush=True)


def collect(root):
    p=verified_contract(root);sys.path.insert(0,p['client']);import carla,sidecar
    from ready_policy_sidecar import ReadyPolicyEnvironment
    args=sidecar.parse_args(['--port','25200','--exclusive','--expected-map','Town01','--timeout','25']);out=root/'collection'
    if out.exists():raise ValueError('no repeated collection')
    out.mkdir();env=None;original=sidecar.matching_frame;last=[None];results=[]
    def tap(*a,**k):
        image=original(*a,**k);last[0]=image;return image
    def physical():
        snap=env.world.get_snapshot();a=snap.find(env.vehicle.id);v=a.get_velocity();t=a.get_transform();return dict(frame=snap.frame,time=snap.timestamp.elapsed_seconds,speed=math.sqrt(v.x*v.x+v.y*v.y+v.z*v.z),horizontal_speed=math.hypot(v.x,v.y),position=[t.location.x,t.location.y,t.location.z],readback={k:getattr(env.vehicle.get_control(),k) for k in ('steer','throttle','brake')})
    try:
        sidecar.matching_frame=tap;env=ReadyPolicyEnvironment(args,carla,json.loads((root/'catalog.json').read_text()),out/'telemetry',prep_ticks=32,rollin_deadline=28);env.activate()
        for i,trial in enumerate(p['trials'],1):
            env.reset_route(trial['seed'],trial['case'],'infer')
            if not env.gate.ready:raise RuntimeError('fault experiment requires ready/fullfootprint')
            previous_image=last[0];dropped=[]
            def injected(inbox,expected,timeout,stats=None):
                image=original(inbox,expected,timeout,stats);dropped.append(image);bad=queue.Queue()
                if trial['fault']=='stale':bad.put(previous_image)
                return original(bad,expected,.01,stats)
            sidecar.matching_frame=injected;env.phase='injected_'+trial['fault'];caught=False
            try:env.capture()
            except TimeoutError:caught=True
            finally:sidecar.matching_frame=tap
            assert caught and len(dropped)==1 and env.input_fault
            image=dropped[0];file=f'fault{i}-discarded.bgra';(out/file).write_bytes(image.raw_data);request=physical();assert request['frame']==image.frame and env.applied_control==(0.,0.,1.)
            frame_before=request['frame'];locked=False
            try:env.advance((0.,.4,0.))
            except RuntimeError:locked=True
            assert locked and env.world.get_snapshot().frame==frame_before
            observations=[];streak=0;path=0.;lastpos=request['position'];env.phase='fault_brake_observation'
            for tick in range(1,p['max_brake_observation_ticks']+1):
                env.action_index=tick;frame=env.capture();state=physical();path+=math.hypot(state['position'][0]-lastpos[0],state['position'][1]-lastpos[1]);lastpos=state['position'];state.update(tick=tick,path_m=path,input_fault_latched=bool(env.input_fault),submitted=list(env.applied_control));observations.append(state)
                stopped=state['horizontal_speed']<=p['stop_horizontal_mps'] and state['speed']<=p['stop_total_mps'];streak=streak+1 if stopped else 0
                if streak>=p['stop_streak']:break
            stopped=streak>=p['stop_streak'];terminal=dict(collisions=len(env.collisions),lane_invasions=len(env.invasions));fault_episode=env.reset_count
            # Deliberate operator-like RESET:do not auto-clear fault while observing.
            recovery=env.reset_route(trial['recovery_seed'],trial['case'],'infer');recovery_ready=env.gate.ready;reset_cleared=not env.input_fault;before=env.last_snapshot.frame
            if recovery_ready:feedback=env.advance((0.,.1,0.));recovery_feedback=feedback[0]==before+1 and abs(env.applied_control[1]-.1)<1e-6
            else:recovery_feedback=False
            result=dict(trial=i,**trial,fault_episode=fault_episode,recovery_episode=env.reset_count,ready=True,injected_real_discarded_frame=image.frame,previous_real_frame=previous_image.frame,discarded_file=file,discarded_sha256=digest(out/file),camera_timestamp=image.timestamp,caught_timeout=True,full_brake_requested=True,request_state=request,actuation_locked=locked,blocked_attempt_did_not_tick=True,observations=observations,stopped=stopped,stop_ticks=len(observations),stopping_path_m=path,stop_seconds=observations[-1]['time']-request['time'],terminal=terminal,recovery_ready=recovery_ready,explicit_reset_cleared_fault=reset_cleared,recovery_feedback=recovery_feedback)
            results.append(result);write_json(root/'results.json',results);print(json.dumps({k:result[k] for k in ('trial','fault','stopped','stop_ticks','stopping_path_m','stop_seconds','recovery_ready','actuation_locked')}),flush=True)
        assert env.reset_count==8
    finally:
        sidecar.matching_frame=original
        if env is not None:env.close()


def audit(root):
    p=verified_contract(root,archived_sources=True);results=json.loads((root/'results.json').read_text());assert len(results)==4;captures=0
    for r in results:
        assert r['caught_timeout'] and r['full_brake_requested'] and r['actuation_locked'] and r['blocked_attempt_did_not_tick'];assert digest(root/'collection'/r['discarded_file'])==r['discarded_sha256'];assert r['injected_real_discarded_frame']==r['request_state']['frame']==r['previous_real_frame']+1
        rows=r['observations'];assert len(rows)<=30 and all(x['input_fault_latched'] and x['submitted']==[0.,0.,1.] and abs(x['time']-r['request_state']['time']-x['tick']*.05)<1e-5 for x in rows)
        # Cached getter may lag early submissions;keep every sample,do not
        # misrepresent it as an instantaneous physical acknowledgement.
        if r['stopped']:assert all(abs(x['readback']['brake']-1)<1e-6 and abs(x['readback']['throttle'])<1e-6 for x in rows[-3:])
        if r['stopped']:assert all(x['horizontal_speed']<=.05 and x['speed']<=.07 for x in rows[-3:])
    for folder in (root/'collection/telemetry').glob('episode*'):
        fs=list(map(json.loads,(folder/'frames.jsonl').read_text().splitlines()));captures+=len(fs)
        for f in fs:assert digest(folder/f['raw_file'])==f['raw_bgra_sha256'] and digest(folder/f['rgb_file'])==f['decoded_rgb_sha256'] and f['frame']==f['world_frame'] and not f['external_dynamic_actors']
    cleanup=json.loads((root/'collection/telemetry/session-cleanup.json').read_text());assert cleanup==dict(resets=8,actors_remaining=0,settings_restored=True,weather_restored=True)
    accepted=all(r['stopped'] and r['stopping_path_m']<=p['max_stopping_path_m'] and r['recovery_ready'] and r['explicit_reset_cleared_fault'] and r['recovery_feedback'] and not r['terminal']['collisions'] and not r['terminal']['lane_invasions'] for r in results)
    value=dict(accepted=accepted,fault_injections=4,explicit_recovery_resets=4,native_logged_captures=captures,additional_discarded_actual_sensor_images=4,results=results,cleanup=cleanup,training=0,policy_forwards=0,limits='controlled CARLA low-speed injected drop/stale matcher faults only;not realvehicle or arbitrary-fault safety certification')
    write_json(root/'analysis.json',value);print(json.dumps({k:value[k] for k in ('accepted','fault_injections','explicit_recovery_resets','native_logged_captures')}),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--action',required=True,choices=['freeze','run','collect','audit']);a.add_argument('--output',required=True);a.add_argument('--base');a.add_argument('--client');o=a.parse_args();root=pathlib.Path(o.output).resolve();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if o.action=='freeze':freeze(root,pathlib.Path(o.base).resolve(),pathlib.Path(o.client).resolve())
    elif o.action=='collect':collect(root)
    elif o.action=='audit':audit(root)
    else:run(root,collector='physical_fault_experiment.py',audit_fn=audit,budget_root=root.parent)
