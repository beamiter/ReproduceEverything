#!/usr/bin/env python3
"""Freeze/run one bounded real-camera hypothesis probe; teacher drives, no training."""
import argparse,copy,hashlib,json,os,pathlib,random,shutil,signal,subprocess,sys,time
from runtime import IMAGE
REPO=pathlib.Path(__file__).resolve().parents[2]
def digest(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def write_json(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
def probe_catalog(original):
    out=copy.deepcopy(original);base=next(c for c in original['cases'] if c['road']==13 and c['road_kind']=='right' and c['id'].endswith('_center'));out['cases']=[]
    for block,offset in zip('abc',[.66,.70,.74]):
        for stage,s in [('early',2.5),('late',6.1)]:
            for heading,yaw in [('nonnegative',5.),('negative',-3.)]:
                out['cases'].append(dict(copy.deepcopy(base),id='probe_'+block+'_'+stage+'_'+heading,initial_offset_m=offset,initial_yaw_deg=yaw,probe_spawn_s=s,probe_block=block,probe_stage=stage,probe_heading=heading))
    random.Random(924000).shuffle(out['cases']);return out
def freeze(args,root):
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('output must be empty')
    road=pathlib.Path(args.road).resolve();matched=pathlib.Path(args.matched).resolve();source=road/'train-catalog.json';catalog=probe_catalog(json.loads(source.read_text()));write_json(root/'catalog.json',catalog)
    plan=dict(catalog=str(root/'catalog.json'),case_ids=[c['id'] for c in catalog['cases']],seeds=list(range(922001,922013)))
    inputs=[source,root/'catalog.json']
    for arm in ('old_two','new_six'):
        checkpoint=matched/'fits'/arm/'diagnostic-policy.jls';plan[arm+'_checkpoint']=str(checkpoint);inputs.append(checkpoint)
    plan.update(input_paths=list(map(str,inputs)),input_sha256=[digest(p) for p in inputs]);(root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in plan.items())+'\n')
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_STATE_PROBE.md']
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),hypothesis='fixed originalTRAIN weather;new later-progress,negative-heading right recovery can still cause positive predictions',logical_split='hypothesis-driven development diagnostic,not blind test or TRAIN',case_ids=plan['case_ids'],seeds=plan['seeds'],catalog=str(root/'catalog.json'),weather_seed=321012,order_seed=924000,design='2stages x2heading levels x3offset blocks,shuffled fixed order',spawn_s={'early':2.5,'late':6.1},yaw_deg={'negative':-3.,'nonnegative':5.},offsets=[.66,.70,.74],initialization='full independent actor/sensor reset,28 brakeheld warmup;set_target_velocity3m/s along measured yaw then one zero-control physics preparation tick; remaining99 ticks teacher only',
        primary=dict(first_teacher_steps=10,speed=[2.75,3.25],cte=[.55,.9],progress={'early':[1.8,3.8],'late':[4.8,7.8]},heading={'negative':[-.15,-.02],'nonnegative':[0.,.15]},desired_steer_lt=-.02,pred_positive_gt=0.,obvious_positive_gt=.05,min_qualified_per_episode=3,min_consecutive_obvious=3),
        inference='two frozen models see only actualRGB,measuredspeed,navigation; their outputs never submitted; teacher raw/static/rate-limited targets queried before actual teacherSTEP',
        decision='permodel:if each3 late_negative episodes has>=3primaryqualified and>=3consecutiveobvious wrong,supports localized fixed-weather observation;if all3qualified and allqualified predictions<=0,counterevidence;otherwise mixed or insufficient target hits. Never infer unique cause/driving ability',
        pairing=dict(stage_pairs='same block and assigned heading; first prepared nuisance speed<=.15m/s,cte<=.06m,heading<=1.5deg,pitch/roll<=.5deg,z<=.02m',heading_pairs='same block/stage;first speed<=.15,cte<=.06,progress<=.25m,pitch/roll<=.5deg,z<=.02m',weather_all_numeric_delta=1e-4,camera_physics='baseline formal64x40RGB,fov90,frontx1.5/z1.6,dt.05,Epic,originalphysics',limitations='stage changes location and reference curvature; heading magnitudes are asymmetric; teacherfeedback changes trajectories; absolute render history/pixels not controlled; failed pairs retained'),
        max_resets=12,max_post_warmup_actions_per_reset=100,max_teacher_steps_per_reset=99,max_source_observations=1188,max_camera_captures=1536,max_online_model_forwards=2376,offline_replay='one all-source batch/model if anysource;max2forwards,raw/source/context hash and outputs tolerance2e-6',max_native_wall_seconds=1800,max_offline_stage_seconds=600,max_new_bytes=2147483648,min_free_bytes=16106127360,min_runtime_start_free_bytes=42949672960,container='juliafun-carla-state-probe-20261022',ports=[25200,25201],image=IMAGE,quality='Epic',map='Town01',traffic='no traffic,36lightsfixedgreen;not traffic compliance',client=str(pathlib.Path(args.client).resolve()),julia=args.julia,
        training=0,optimizer_steps=0,heldout=0,model_driving=False,published=False,uploaded=False,official_api='https://carla.readthedocs.io/en/0.9.16/python_api/#carla.Actor.set_target_velocity',inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',contract);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print('Frozen12resets x(max1preparation+99teacher);fixedweather;two shadow policies only',flush=True)
def run(root,prepared=False,policy=False,budget_root=None,program=None,audit_script=None):
    if (root/'collection').exists() or (root/'collection-server').exists():raise ValueError('output exists; no reset/restart')
    plan=json.loads((root/'contract.json').read_text());assert digest(root/'contract.json')==(root/'contract.sha256').read_text().strip()
    for p,h in plan['inputs'].items():assert digest(p)==h,p
    for n,h in plan['sources'].items():assert digest(REPO/n)==h,n
    peak=0;stages=[];env=dict(os.environ,JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');budget_root=root if budget_root is None else pathlib.Path(budget_root);measurements=0
    def measure(server=None):
        nonlocal peak,measurements
        files=sum(p.stat().st_size for p in budget_root.rglob('*') if p.is_file());rw=0
        if server and (server/'container-id.txt').exists():
            cid=(server/'container-id.txt').read_text().strip();r=subprocess.run(['docker','inspect','--size',cid,'--format','{{.SizeRw}}'],capture_output=True,text=True,timeout=15)
            if r.returncode==0:rw=int(r.stdout)
        used=files+rw+(20*1024**2 if server else 0)+int(plan.get('prior_accounted_bytes',0));free=shutil.disk_usage(root).free;peak=max(peak,used)
        sample=dict(utc=time.time(),file_bytes=files,container_rw_bytes=rw,total_accounted_new_bytes=used,free_bytes=free);measurements+=1
        if server and (server/'container-id.txt').exists() and measurements%5==0:
            active=subprocess.run(['docker','inspect',cid,'--format','{{.State.Running}}'],capture_output=True,text=True,timeout=5)
            sample['owned_runtime_active']=active.returncode==0 and active.stdout.strip()=='true'
            if shutil.which('nvidia-smi'):
                gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=5);sample['global_gpu_snapshot']=dict(exit=gpu.returncode,stdout=gpu.stdout.strip(),stderr=gpu.stderr.strip())
        with (root/'budget.jsonl').open('a') as stream:stream.write(json.dumps(sample)+'\n')
        if used>plan.get('max_new_bytes',2147483648) or files+rw+(20*1024**2 if server else 0)>plan.get('max_stage_new_bytes',2147483648) or free<16106127360:raise RuntimeError('fixed disk/free-space budget')
    def stage(name,command,live=False):
        server=root/(name+'-server') if live else None
        if live:command=[sys.executable,'e2e/carla/runtime.py','--client-path',plan['client'],'--map',plan.get('map','Town01'),'--quality','Epic','--name',plan['container'],'--output',str(server),'--']+command
        started=time.monotonic();measure()
        with (root/(name+'.log')).open('w') as log:
            child=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    measure(server)
                    if time.monotonic()-started>plan.get('max_native_wall_seconds' if live else 'max_offline_stage_seconds',1800 if live else 600):raise TimeoutError('frozen stage wall budget')
                    time.sleep(2)
                code=child.returncode
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=90)
                    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
        stages.append(dict(stage=name,exit=code));write_json(root/'stages.json',stages);measure()
        if code:raise RuntimeError(name+' failed;no implicit retry or extrareset')
        print(name+' complete',flush=True)
    try:
        if program not in (None,'e2e/run_carla_center_dagger.jl','e2e/run_carla_weather_pairs.jl') or audit_script not in (None,'e2e/carla/analyze_center_dagger.py','e2e/carla/analyze_weather_pairs.py'):raise ValueError('unsupported collector override')
        base=[plan['julia'],'--startup-file=no','--project=e2e',program or ('e2e/run_carla_ready_policy.jl' if policy else 'e2e/run_carla_ready_probe.jl' if prepared else 'e2e/run_carla_state_probe.jl'),'--plan',str(root/'paths.toml')]
        stage('collection',base+['--action','collect','--client-path',plan['client'],'--output',str(root/'collection')],True)
        stage('native-audit',[sys.executable,audit_script or ('e2e/carla/analyze_ready_policy.py' if policy else 'e2e/carla/analyze_state_probe.py'),'--run',str(root)]+(['--prepared'] if prepared and not policy else []))
        stage('replay',base+['--action','replay','--collection',str(root/'collection'),'--output',str(root/'replay')])
        result=dict(status='bounded_complete',peak_accounted_new_bytes=peak,remaining_free_bytes=shutil.disk_usage(root).free,stages=stages,training=0,heldout=int(plan.get('heldout',0)),model_driving=policy,published=False,uploaded=False)
    except BaseException as exc:
        result=dict(status='stopped',error=type(exc).__name__+': '+str(exc),stages=stages,peak_accounted_new_bytes=peak,retried=False);write_json(root/'outcome.json',result);raise
    write_json(root/'outcome.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',choices=['freeze','run'],required=True);p.add_argument('--output',required=True)
    for name in ('road','matched','client','julia'):p.add_argument('--'+name)
    a=p.parse_args();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()));root=pathlib.Path(a.output).resolve()
    if a.action=='freeze':
        if not all(getattr(a,k) for k in ('road','matched','client','julia')):p.error('freeze source paths required')
        freeze(a,root)
    else:run(root)
