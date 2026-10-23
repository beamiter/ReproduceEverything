#!/usr/bin/env python3
"""Freeze and execute ONE four-reset state preparation calibration, no model load."""
import argparse
import copy
import hashlib
import json
import math
import os
import pathlib
import random
import shutil
import signal
import struct
import subprocess
import sys
import time
from runtime import IMAGE

REPO = pathlib.Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')


def calibration_catalog(original):
    out = copy.deepcopy(original)
    base = next(c for c in original['cases'] if c['road'] == 13 and c['road_kind'] == 'right' and c['id'].endswith('_center'))
    out['cases'] = []
    for stage, s in [('early', 2.5), ('late', 6.1)]:
        for heading, yaw in [('nonnegative', 5.), ('negative', -3.)]:
            out['cases'].append(dict(copy.deepcopy(base), id='ready_'+stage+'_'+heading,
                initial_offset_m=0., initial_yaw_deg=0., target_offset_m=.70, target_yaw_deg=yaw,
                probe_spawn_s=s, probe_stage=stage, probe_heading=heading))
    random.Random(934000).shuffle(out['cases'])
    return out


def freeze(root, road, client,version='v1'):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('freeze requires an empty new output')
    catalog = calibration_catalog(json.loads(road.read_text()))
    write_json(root/'catalog.json', catalog)
    prep,deadline=(20,16) if version=='v1' else (32,28)
    sources = list((REPO/'e2e/carla').glob('*.py')) + [REPO/'docs/CARLA_READY_CALIBRATION.md',REPO/'docs/CARLA_READY_TIME_V2.md']
    contract = dict(base_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        stage='state_preparation_calibration_'+version, max_resets=4, seeds=list(range(934001,934005)) if version=='v1' else list(range(944001,944005)),
        cases=[c['id'] for c in catalog['cases']], max_preparation_ticks=prep,rollin_deadline=deadline,warmup_ticks=28,
        driver='teacher controlled diagnostic with explicit artificial initialization; not autonomous',
        method=f'center start,28brake warmup;manualgear1 natural teacher rollin to2 consecutive measured speeds[2.75,3.25] bytick{deadline};ONE reanchor with norm<=min(measured,3);then automatic original teacher,3 consecutive unclamped free measured ready ticks;total<={prep}',
        reanchor='landing reference segment containing original nominal s,end minus.05m;body pose backproject4ticks at min(measured,3),offset.70,targetyaw-3/+5deg;preserve settled z/pitch/roll;one target angularvelocity0;no repeated clamps',
        readiness=dict(speed=[2.75,3.25],cte=[.55,.9],progress={'early':[1.8,3.8],'late':[4.8,7.8]},
            heading={'negative':[-.15,-.02],'nonnegative':[0.,.15]},assigned_heading_error_deg=1.5,
            settled_z_m=.02,settled_pitch_roll_deg=.5,terminal=0,consecutive_free_ticks=3),
        pair_limits=dict(speed=.15,cte=.06,heading_deg=1.5,pitch_roll_deg=.5,z=.02,progress=.25,weather=1e-4),
        acceptance='ALL4 ready plus both stage pairs and both heading pairs satisfy unchanged nuisance limits;full native decode/frame/control audit passes. Otherwise STOP;no reanchor-method changes,extraresets or threshold relaxation',
        conditional_retest=dict(max_resets=12,max_main_steps=100,max_prep_ticks=prep,offsets=[.66,.70,.74],
            stages=['early','late'],headings=['negative','nonnegative'],nominal_s=[2.5,6.1],yaw_deg=[-3.,5.],
            seeds=list(range(935001,935013)),order_seed=935000,driver='teacher only;2frozen candidates shadow after readiness only',
            primary='unchanged previous first10 main sources and original state/negative target/obvious-positive/run criteria;missed and failed-ready resets retained',
            release='freeze separate v2 protocol ONLY after calibration acceptance;not automatically start on failed calibration'),
        main_steps=0,policy_forwards=0,training=0,heldout=0,model_loaded=False,
        weather_seed=321012,camera='formal baseline64x40RGB fov90 x1.5/z1.6',dt=.05,
        image=IMAGE,quality='Epic',map='Town01',ports=[25200,25201],
        container='juliafun-carla-ready-calibration-'+version+'-20261022',client=str(client),
        max_new_bytes=2147483648,min_free_bytes=16106127360,min_start_free_bytes=42949672960,
        max_native_wall_seconds=1800,inputs={str(road):digest(road),str(root/'catalog.json'):digest(root/'catalog.json')},
        sources={str(p.relative_to(REPO)):digest(p) for p in sources},
        limits='hypothesis-driven development diagnostic,not TRAIN or blind heldout;no model or driving inference;reference is piecewise polyline;getter is cached;physics steering/tire state not fully observed',
        official_api='https://carla.readthedocs.io/en/0.9.16/python_api/')
    write_json(root/'contract.json', contract)
    (root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO); dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print(f'Frozen4resets,<={prep}prep ticks each,0models/0main steps',flush=True)


def verified_contract(root, archived_sources=False):
    contract=json.loads((root/'contract.json').read_text())
    if digest(root/'contract.json')!=(root/'contract.sha256').read_text().strip():
        raise ValueError('contract hash changed')
    for p,h in contract['inputs'].items():
        if digest(p)!=h:raise ValueError('input changed: '+p)
    for p,h in contract['sources'].items():
        # Native execution must use current frozen code. Later read-only audit
        # verifies the immutable executed snapshot, permitting documented fixes
        # to the auditor without re-running or relabelling the native experiment.
        source=(root/'source'/p) if archived_sources else (REPO/p)
        if digest(source)!=h:raise ValueError('source changed: '+p)
    return contract


def float32_control(values):
    """VehicleControl C++ fields use float32; submitted Python ledger is float64."""
    return [struct.unpack('f',struct.pack('f',v))[0] for v in values]


def collect(root):
    plan=verified_contract(root)
    if (root/'calibration').exists():raise ValueError('calibration exists; no repeat')
    sys.path.insert(0,plan['client'])
    import carla
    from ready_sidecar import ReadyEnvironment
    from sidecar import parse_args
    args=parse_args(['--port','25200','--expected-map','Town01','--exclusive','--dt','.05'])
    env=None;results=[]
    try:
        env=ReadyEnvironment(args,carla,json.loads((root/'catalog.json').read_text()),root/'calibration',
                             prep_ticks=plan['max_preparation_ticks'],rollin_deadline=plan.get('rollin_deadline',16))
        env.activate()
        for case,seed in zip(plan['cases'],plan['seeds']):
            env.reset_route(seed,case,'collect')
            result=dict(case=case,seed=seed,episode=env.reset_count,**env.preparation_result)
            results.append(result);write_json(root/'calibration-results.json',results)
            print(json.dumps(dict(completed=len(results),case=case,ready=result['ready'],ticks=result['preparation_ticks'],reason=result['reason'],failures=result['last_failures'],speed=result['final']['speed'])),flush=True)
    finally:
        if env is not None:env.close()


def pairs(results,catalog,limits):
    bycase={c['id']:c for c in catalog['cases']};out=[]
    for kind in ('stage','heading'):
        key='probe_heading' if kind=='stage' else 'probe_stage'
        for value in sorted({c[key] for c in catalog['cases']}):
            a,b=[r for r in results if bycase[r['case']][key]==value]
            x,y=a['final'],b['final']
            delta=dict(speed=abs(x['speed']-y['speed']),cte=abs(x['signed_cte']-y['signed_cte']),
                heading_deg=abs(math.degrees(x['signed_heading']-y['signed_heading'])),
                pitch=abs(x['pitch']-y['pitch']),roll=abs(x['roll']-y['roll']),z=abs(x['z']-y['z']),progress=abs(x['s']-y['s']))
            checks=dict(ready=a['ready'] and b['ready'],speed=delta['speed']<=limits['speed'],
                cte=delta['cte']<=limits['cte'],pitch=delta['pitch']<=limits['pitch_roll_deg'],
                roll=delta['roll']<=limits['pitch_roll_deg'],z=delta['z']<=limits['z'])
            checks['heading' if kind=='stage' else 'progress']=delta['heading_deg']<=limits['heading_deg'] if kind=='stage' else delta['progress']<=limits['progress']
            out.append(dict(kind=kind,level=value,cases=[a['case'],b['case']],delta=delta,checks=checks,passed=all(checks.values())))
    return out


def audit(root):
    from ready_gate import readiness_failures,ReadyGate
    plan=verified_contract(root,archived_sources=True);results=json.loads((root/'calibration-results.json').read_text());catalog=json.loads((root/'catalog.json').read_text());bycase={c['id']:c for c in catalog['cases']}
    if len(results)!=4 or [r['case'] for r in results]!=plan['cases']:raise ValueError('reset count/order mismatch')
    rows_all=[];prep_total=0;checks=0;weather=[];episodes=[]
    for r in results:
        folder=root/'calibration'/('episode'+str(r['episode']))
        frames=[json.loads(s) for s in (folder/'frames.jsonl').read_text().splitlines()]
        prep=[json.loads(s) for s in (folder/'preparation.jsonl').read_text().splitlines()]
        if len(frames)!=28+len(prep) or len(prep)>plan['max_preparation_ticks'] or len(prep)!=r['preparation_ticks']:raise ValueError('capture/preparation budget')
        gate=ReadyGate(plan['max_preparation_ticks']);byframe={f['frame']:f for f in frames}
        for i,f in enumerate(frames):
            bgra=(folder/f['raw_file']).read_bytes();rgb=(folder/f['rgb_file']).read_bytes()
            decoded=bytes(v for j in range(0,len(bgra),4) for v in (bgra[j+2],bgra[j+1],bgra[j]))
            if len(bgra)!=10240 or len(rgb)!=7680 or decoded!=rgb or digest(folder/f['raw_file'])!=f['raw_bgra_sha256'] or digest(folder/f['rgb_file'])!=f['decoded_rgb_sha256']:raise ValueError('native image/hash/decode')
            if f['frame']!=f['world_frame'] or abs(f['image_timestamp']-f['world_elapsed'])>1e-6 or abs(f['world_delta']-.05)>1e-6:raise ValueError('native temporal alignment')
            if i and (f['frame']!=frames[i-1]['frame']+1 or abs(f['image_timestamp']-frames[i-1]['image_timestamp']-.05)>1e-6):raise ValueError('missing or repeated capture')
            if f['external_dynamic_actors']:raise ValueError('external dynamic actor')
            if abs(math.hypot(*f['vehicle_velocity'][:2])-f['ground_speed'])>1e-9:raise ValueError('speed truth mismatch')
            if not f['native_control_readback']:raise ValueError('missing cached control readback')
            weather.append(f['weather']);checks+=1
        for i,p in enumerate(prep):
            if p['tick']!=i+1 or p['source']['frame']!=frames[27+i]['frame'] or p['measured']['frame']!=frames[28+i]['frame']:raise ValueError('preparation ledger alignment')
            f=byframe[p['measured']['frame']]
            if float32_control(f['applied_before_capture'])!=[p['submitted'][k] for k in ('steer','throttle','brake')]:raise ValueError('submitted control mismatch after exact VehicleControl float32 conversion')
            fail=readiness_failures(p['measured'],bycase[r['case']],r['settled'])
            gate.observe(p['measured']['frame'],fail,p['phase']=='verify')
            if fail!=p['failures'] or gate.ready!=p['ready'] or gate.streak!=p['consecutive_ready']:raise ValueError('gate replay mismatch')
        if gate.ready!=r['ready'] or r['main_steps'] or r['policy_forwards'] or r['model_loaded']:raise ValueError('calibration illegally entered main/inference')
        reanchor=r['reanchor']
        if reanchor and math.hypot(*reanchor['velocity'][:2])>min(reanchor['source_measured_speed'],3.)+1e-9:raise ValueError('increased speed request')
        info=json.loads((folder/'episode.json').read_text());episodes.append(info)
        rows_all+=frames;prep_total+=len(prep)
    drift=max(abs(w[k]-weather[0][k]) for w in weather for k,v in w.items() if isinstance(v,(int,float)) and not isinstance(v,bool))
    if drift>plan['pair_limits']['weather']:raise ValueError('weather drift')
    for info in episodes[1:]:
        for key in ('requested_camera','actor_camera_attributes','vehicle_physics','world_settings'):
            if info[key]!=episodes[0][key]:raise ValueError('formal configuration drift: '+key)
    cleanup=json.loads((root/'calibration/session-cleanup.json').read_text())
    if cleanup!={'resets':4,'actors_remaining':0,'settings_restored':True,'weather_restored':True}:raise ValueError('native actor/settings cleanup')
    comparison=pairs(results,catalog,plan['pair_limits']);accepted=all(r['ready'] for r in results) and all(p['passed'] for p in comparison)
    report=dict(status='calibration_passed' if accepted else 'calibration_failed_stop',ready_resets=sum(r['ready'] for r in results),resets=4,
        preparation_ticks=prep_total,camera_captures=len(rows_all),native_frame_checks=checks,gate_replay_ticks=prep_total,weather_max_delta=drift,
        pairs=comparison,retest_resets=0,main_steps=0,policy_forwards=0,training=0,heldout=0,
        acceptance=accepted,resource_cleanup=cleanup,conclusion='state calibration only; no policy hypothesis inference. Conditional retest must remain blocked unless acceptance true')
    write_json(root/'native-audit.json',report);print(json.dumps({k:v for k,v in report.items() if k!='pairs'}),flush=True)


def run(root):
    plan=verified_contract(root)
    if (root/'calibration').exists() or (root/'server').exists():raise ValueError('native run already exists; no repeat')
    command=[sys.executable,'e2e/carla/runtime.py','--client-path',plan['client'],'--map','Town01','--quality','Epic','--name',plan['container'],'--output',str(root/'server'),'--',sys.executable,'e2e/carla/ready_experiment.py','--action','collect','--output',str(root)]
    peak=0;started=time.monotonic();code=None
    with (root/'native.log').open('w') as log:
        child=subprocess.Popen(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
        try:
            while child.poll() is None:
                used=sum(p.stat().st_size for p in root.rglob('*') if p.is_file());rw=0
                if (root/'server/container-id.txt').exists():
                    cid=(root/'server/container-id.txt').read_text().strip();r=subprocess.run(['docker','inspect','--size',cid,'--format','{{.SizeRw}}'],text=True,capture_output=True,timeout=15)
                    if r.returncode==0:rw=int(r.stdout)
                accounted=used+rw+20*1024**2;peak=max(peak,accounted);free=shutil.disk_usage(root).free
                with (root/'budget.jsonl').open('a') as stream:stream.write(json.dumps(dict(utc=time.time(),file_bytes=used,container_rw_bytes=rw,total_accounted_new_bytes=accounted,free_bytes=free))+'\n')
                if accounted>plan['max_new_bytes'] or free<plan['min_free_bytes']:raise RuntimeError('frozen disk budget')
                if time.monotonic()-started>plan['max_native_wall_seconds']:raise TimeoutError('frozen native wall budget')
                time.sleep(2)
            code=child.returncode
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=45)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
            write_json(root/'run-outcome.json',dict(exit=child.returncode,peak_accounted_bytes=peak,free_bytes=shutil.disk_usage(root).free,elapsed_seconds=time.monotonic()-started,retried=False))
    if code:raise RuntimeError('native calibration failed; no retry')
    audit(root)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['freeze','run','collect','audit']);p.add_argument('--output',required=True);p.add_argument('--road');p.add_argument('--client');p.add_argument('--version',choices=['v1','v2'],default='v1');a=p.parse_args()
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root=pathlib.Path(a.output).resolve()
    if a.action=='freeze':
        if not a.road or not a.client:p.error('freeze requires road and client')
        freeze(root,pathlib.Path(a.road).resolve(),pathlib.Path(a.client).resolve(),a.version)
    elif a.action=='run':run(root)
    elif a.action=='collect':collect(root)
    else:audit(root)
