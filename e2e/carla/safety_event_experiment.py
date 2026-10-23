#!/usr/bin/env python3
"""Four short native resets to attribute lane events to preparation/main frames."""
import argparse,json,pathlib,shutil,signal,subprocess,sys,time
from runtime import IMAGE
from ready_experiment import REPO,digest,write_json,verified_contract


def freeze(root,policy,client):
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('new empty output required')
    source=policy/'catalog.json';catalog=json.loads(source.read_text());catalog['cases']=[c for c in catalog['cases'] if c['side']=='left'];write_json(root/'catalog.json',catalog)
    cases=['policy_left_a','policy_left_b','policy_left_b','policy_left_a'];drivers=['teacher','speed_only','teacher','speed_only'];seeds=[966101,966102,966102,966101]
    sources=list((REPO/'e2e/carla').glob('*.py'))+[REPO/'docs/CARLA_SAFETY_EVENT_DIAG.md']
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),version='lane_event_frame_diagnostic_v1',
        cases=cases,drivers=drivers,seeds=seeds,max_resets=4,max_main_steps=8,max_preparation_ticks=32,
        question='event.frame<=ready_frame indicates preparation event observed late;event.frame>ready_frame indicates main detection,not unique causal origin',
        preparation='unchanged v2,one declared reanchor,3free readiness;no sensor recreation,event clearing or threshold changes',
        intervention='teacher vs speed-only on two previously used development conditions;no model inference/training;not blind test or policy capability',
        client=str(client),container='juliafun-carla-safety-events-v1-20261022',image=IMAGE,quality='Epic',map='Town01',ports=[25200,25201],
        max_new_bytes=2147483648,min_free_bytes=16106127360,max_native_wall_seconds=600,training=0,policy_forwards=0,heldout=0,
        inputs={str(source):digest(source),str(root/'catalog.json'):digest(root/'catalog.json')},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',contract);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print('Frozen4resets,<=32prep+8main,teacher/speed-only,0models',flush=True)


def collect(root):
    plan=verified_contract(root)
    if (root/'collection').exists():raise ValueError('no repeated collection')
    sys.path.insert(0,plan['client']);import carla
    from sidecar import parse_args
    from ready_sidecar import ReadyEnvironment
    from ready_policy_sidecar import ReadyPolicyEnvironment
    args=parse_args(['--port','25200','--expected-map','Town01','--exclusive']);catalog=json.loads((root/'catalog.json').read_text());out=[]
    for i,(case,driver,seed) in enumerate(zip(plan['cases'],plan['drivers'],plan['seeds']),1):
        env=None;trace=[]
        try:
            cls=ReadyEnvironment if driver=='teacher' else ReadyPolicyEnvironment
            env=cls(args,carla,catalog,root/'collection'/('reset'+str(i)),prep_ticks=32,rollin_deadline=28);env.activate()
            frame=env.reset_route(seed,case,'collect' if driver=='teacher' else 'infer');prepared=dict(env.preparation_result)
            def reference():
                location=env.last_snapshot.find(env.vehicle.id).get_transform().location
                wp=env.world.get_map().get_waypoint(location,project_to_road=True,lane_type=carla.LaneType.Driving)
                return dict(road_id=wp.road_id,lane_id=wp.lane_id,lane_width=wp.lane_width,reference_location=[wp.transform.location.x,wp.transform.location.y,wp.transform.location.z],left_marking=str(wp.left_lane_marking.type),right_marking=str(wp.right_lane_marking.type))
            initial_reference=reference()
            if env.gate.ready:
                for step in range(1,9):
                    if env.latest_metrics['terminal']:break
                    source=frame[0];info=env.teacher_info() if driver=='teacher' else None
                    if driver=='teacher':frame=env.teacher_step()
                    else:
                        drive=.7*(3.-frame[4]);frame=env.advance((0.,max(0.,drive),max(0.,-drive)))
                    trace.append(dict(step=step,source_frame=source,target_frame=frame[0],actual_control=list(env.applied_control),teacher_info=info,measured=env.measured_state(frame),lane_events=list(env.invasions),collision_events=list(env.collisions),reference=reference()))
            record=dict(reset=i,case=case,driver=driver,seed=seed,ready=env.gate.ready,ready_frame=env.gate.frame,preparation=prepared,initial_reference=initial_reference,main_steps=len(trace),trace=trace)
            out.append(record);write_json(root/'results.json',out);print(json.dumps(dict(reset=i,case=case,driver=driver,ready=env.gate.ready,main_steps=len(trace),events=list(env.invasions),ready_frame=env.gate.frame)),flush=True)
        finally:
            if env is not None:env.close()


def audit(root):
    plan=verified_contract(root,archived_sources=True);results=json.loads((root/'results.json').read_text());assert len(results)==4;report=[];captures=0
    for r in results:
        d=root/'collection'/('reset'+str(r['reset']))/'episode1';frames=list(map(json.loads,(d/'frames.jsonl').read_text().splitlines()));p=[json.loads(x) for x in (d/'preparation.jsonl').read_text().splitlines()];anchor=next(f['frame'] for f in frames if f['phase']=='prepare_anchor');seen={}
        assert len(frames)==28+len(p)+r['main_steps'] and r['main_steps']<=8 and len(p)<=32
        for f in frames:
            assert f['frame']==f['world_frame'] and abs(f['image_timestamp']-f['world_elapsed'])<1e-6
            for event in f['lane_invasion_event_frames']:seen.setdefault(event,f['frame'])
            assert digest(d/f['raw_file'])==f['raw_bgra_sha256'] and digest(d/f['rgb_file'])==f['decoded_rgb_sha256']
        events=[dict(event_frame=e,first_observed_frame=seen[e],observed_after_ticks=seen[e]-e,position='initialization_through_anchor' if e<=anchor else 'free_preparation' if e<=r['ready_frame'] else 'main_detection') for e in sorted(seen)]
        if r['trace']:assert all(e in seen for e in r['trace'][-1]['lane_events'])
        cleanup=json.loads((root/'collection'/('reset'+str(r['reset']))/'session-cleanup.json').read_text());assert cleanup==dict(resets=1,actors_remaining=0,settings_restored=True,weather_restored=True)
        report.append(dict(reset=r['reset'],case=r['case'],driver=r['driver'],ready=r['ready'],ready_frame=r['ready_frame'],anchor_frame=anchor,main_steps=r['main_steps'],events=events,initial_reference=r['initial_reference']));captures+=len(frames)
    value=dict(resets=4,camera_captures=captures,episodes=report,policy_forwards=0,training=0,heldout=0,limits='event frame locates detection,not unique physical origin;teacher and simple control do not demonstrate policy success')
    write_json(root/'analysis.json',value);print(json.dumps(value),flush=True)


def run(root,collector='safety_event_experiment.py',audit_fn=audit,budget_root=None):
    plan=verified_contract(root)
    if (root/'collection').exists() or (root/'server').exists():raise ValueError('already run')
    if collector not in ('safety_event_experiment.py','center_teacher_experiment.py','physical_fault_experiment.py','multiroad_prepare_calibration.py'):raise ValueError('unknown native diagnostic collector')
    command=[sys.executable,'e2e/carla/runtime.py','--client-path',plan['client'],'--name',plan['container'],'--quality','Epic','--map',plan.get('map','Town01'),'--output',str(root/'server'),'--',sys.executable,'e2e/carla/'+collector,'--action','collect','--output',str(root)]
    peak=0;started=time.monotonic();budget_root=root if budget_root is None else pathlib.Path(budget_root);measurements=0
    with (root/'native.log').open('w') as log:
        child=subprocess.Popen(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                files=sum(p.stat().st_size for p in budget_root.rglob('*') if p.is_file());rw=0;cid=None;measurements+=1
                if (root/'server/container-id.txt').exists():
                    cid=(root/'server/container-id.txt').read_text().strip();r=subprocess.run(['docker','inspect','--size',cid,'--format','{{.SizeRw}}'],text=True,capture_output=True,timeout=15)
                    if r.returncode==0:rw=int(r.stdout)
                used=files+rw+20*1024**2+int(plan.get('prior_accounted_bytes',0));peak=max(peak,used);free=shutil.disk_usage(root).free
                sample=dict(utc=time.time(),files=files,container_rw=rw,accounted=used,free=free)
                if cid and measurements%5==0 and shutil.which('nvidia-smi'):
                    active=subprocess.run(['docker','inspect',cid,'--format','{{.State.Running}}'],capture_output=True,text=True,timeout=5);sample['owned_runtime_active']=active.returncode==0 and active.stdout.strip()=='true'
                    gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=5);sample['global_gpu_snapshot']=dict(exit=gpu.returncode,stdout=gpu.stdout.strip(),stderr=gpu.stderr.strip())
                with (root/'budget.jsonl').open('a') as s:s.write(json.dumps(sample)+'\n')
                if used>plan['max_new_bytes'] or free<plan['min_free_bytes'] or time.monotonic()-started>600:raise RuntimeError('fixed space/time budget')
                time.sleep(2)
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=45)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
            write_json(root/'outcome.json',dict(exit=child.returncode,peak_accounted_bytes=peak,free_bytes=shutil.disk_usage(root).free,retried=False))
        if child.returncode:raise RuntimeError('native event diagnostic failed;no retry')
    audit_fn(root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['freeze','run','collect','audit']);p.add_argument('--output',required=True);p.add_argument('--policy');p.add_argument('--client');a=p.parse_args();root=pathlib.Path(a.output).resolve();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if a.action=='freeze':freeze(root,pathlib.Path(a.policy).resolve(),pathlib.Path(a.client).resolve())
    elif a.action=='collect':collect(root)
    elif a.action=='audit':audit(root)
    else:run(root)
