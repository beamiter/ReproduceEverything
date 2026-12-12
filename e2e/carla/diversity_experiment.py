#!/usr/bin/env python3
"""Bounded independent-reset collection and matched offline source-diversity experiment."""
import argparse,copy,hashlib,json,os,pathlib,random,shutil,signal,subprocess,sys,time
try:import tomllib as tomli
except ImportError:import tomli
from experiment_environment import archive_julia_environment
from runtime import IMAGE
from scale_data import digest
REPO=pathlib.Path(__file__).resolve().parents[2]
MAX_NEW=2*1024**3;FREE_FLOOR=15*1024**3

def budget_check(new_bytes,free_bytes):
    if new_bytes>MAX_NEW or free_bytes<FREE_FLOOR:raise RuntimeError('2GiB new-space budget or15GiB free-space floor exceeded')

def benefit_gate(results):
    if len(results)!=2:return False
    old,new=results
    if any(x['updates']!=800 or x['images_exposed']!=51200 for x in results):return False
    if old['initial_parameter_sha256']!=new['initial_parameter_sha256']:return False
    if not new['final_train']['strict_per_side_pass'] or not new['final_development']['strict_per_side_pass']:return False
    a=old['final_development']['parts'];b=new['final_development']['parts']
    return all(b[s+'_learner']['steer_mae']<=.9*a[s+'_learner']['steer_mae'] and b[s]['steer_mae']<=1.05*a[s]['steer_mae'] and b[s]['wrong_sign']<=a[s]['wrong_sign'] for s in ('left','right'))

def build_catalog(train):
    catalog=copy.deepcopy(train);catalog['cases']=[]
    perturbations=[(-.35,-2.),(-.35,2.),(.35,-2.),(.35,2.),(-.2,-1.),(.2,1.)]
    for side in ('left','right'):
        base=next(c for c in train['cases'] if c['road']==13 and c['road_kind']==side and c['id'].endswith('_center'))
        for tag,(offset,yaw) in zip('abcdef',perturbations):catalog['cases'].append(dict(copy.deepcopy(base),id=side+'_div_'+tag,initial_offset_m=offset,initial_yaw_deg=yaw))
    return catalog

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('client-path','road-evidence','control-evidence','ratio-evidence','scale-evidence','output'):p.add_argument('--'+n,required=True)
    p.add_argument('--julia',required=True);a=p.parse_args()
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty; no implicit restart or duplicate collection')
    def interrupted(*_):raise KeyboardInterrupt('bounded diversity stage interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    road=pathlib.Path(a.road_evidence).resolve();control=pathlib.Path(a.control_evidence).resolve();old=pathlib.Path(a.ratio_evidence).resolve();scale=pathlib.Path(a.scale_evidence).resolve();client=str(pathlib.Path(a.client_path).resolve())
    train=json.loads((road/'run-v1/train-catalog.json').read_text());catalog=build_catalog(train);(root/'train-catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
    evaluation=copy.deepcopy(catalog);evaluation['cases']=[dict(copy.deepcopy(next(c for c in catalog['cases'] if c['road_kind']==side)),id=side+'_probe',initial_offset_m=.2 if side=='left' else -.2,initial_yaw_deg=-.75 if side=='left' else .75) for side in ('left','right')]
    (root/'conditional-development-catalog.json').write_text(json.dumps(evaluation,indent=2)+'\n')
    driver=road/'run-v1/model-1/policy.jls';initial=scale/'initialization/initial-policy.jls'
    weather=[]
    for i,c in enumerate(catalog['cases'],1):
        rng=random.Random(780000+i);weather.append(dict(case=c['id'],seed=780000+i,cloudiness=rng.uniform(0.,35.),sun_altitude=rng.uniform(45.,80.),sun_azimuth=rng.uniform(0.,360.),measurement='expected from unchanged seeded_weather recipe'))
    sourcefiles=[q for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)]+[REPO/'docs/CARLA_RECOVERY_DIVERSITY_STAGE.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),image=IMAGE,quality='Epic',map='Town01',dt=.05,formal_camera='unchanged64x40 RGB,fov90,front x1.5/z1.6,default postprocessing',traffic='empty traffic,lights fixed green; no traffic-rule capability',control='same synchronous batch,steer amplitude/rate limits',new_space_budget_bytes=MAX_NEW,minimum_free_bytes=FREE_FLOOR,max_collection_wall_seconds=1800,
        collection_driver='same frozen learner as old dagger-data, current-state teacher labels; no teacher assistance',driver_checkpoint=str(driver),driver_sha256=digest(driver),fresh_initial=str(initial),initial_sha256=digest(initial),train_resets=12,max_steps_per_reset=100,max_raw_frames=1200,weather=weather,
        arm_samples=128,left_right=[64,64],per_side_teacher=56,per_side_recovery=8,recovery_draw_fraction=.375,old_recovery_episodes=2,new_recovery_episodes=12,new_recovery_episode_quotas_per_side=[2,2,1,1,1,1],minimum_source_frame_gap=3,matching='greedy nearest TRAIN speed/.5,cte/.25,heading/4deg,progress/3m; deterministic episode quota and old target order; soft calipers reported, no post-result reselection',
        train='original model/loss/preprocess, freshseed77001 init,Adam.0003,seed77002,batch64,400epochs/800updates/51200draws per arm,no threshold early stop,max180seconds; no augmentation',development='unchanged old96 episode-isolated diagnostics, not fresh tests',offline_gate='new strict TRAIN+DEV per-side loss<=1e-4,steerMAE<=.005/max<=.02,driveMAE<=.02/max<=.05,wrong0; both learnerDEV MAE<=.90old; overallDEV<=1.05old and wrong not increased; equal budgets/init',
        conditional_closed_loop='ONLY if frozen offline gate passes: two new development initial conditions,left/right,seed790001/790002; both models each normal/black/frozen/shuffle/speed_only/fixed=24episodes,max300ticks; strict inherited route/recovery/lane/collision rules; normal2/2 each arm and candidate normal>=each ablation+1 for visual benefit; all failures retained',heldout=0,publication=False,upload=False,
        inputs={str(q):digest(q) for q in [driver,initial,road/'run-v1/train-catalog.json',old/'run-v1/pool.csv',old/'run-v1/development.csv']},sources={str(q.relative_to(REPO)):digest(q) for q in sourcefiles})
    raw=(json.dumps(plan,indent=2,sort_keys=True)+'\n').encode();(root/'contract.json').write_bytes(raw);(root/'contract.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    for q in sourcefiles:
        t=root/'environment/source'/q.relative_to(REPO);t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(q,t)
    archive_julia_environment(REPO/'e2e',root/'environment')
    env=dict(os.environ,JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');stages=[];peak=0
    def measure(serverdir=None):
        nonlocal peak
        files=sum(q.stat().st_size for q in root.rglob('*') if q.is_file());rw=0
        if serverdir and (serverdir/'container-id.txt').exists():
            cid=(serverdir/'container-id.txt').read_text().strip()
            z=subprocess.run(['docker','inspect','--size',cid,'--format','{{.SizeRw}}'],capture_output=True,text=True,timeout=15)
            if z.returncode==0:rw=int(z.stdout)
        used=files+rw+(20*1024**2 if serverdir else 0);peak=max(peak,used);free=shutil.disk_usage(root).free;budget_check(used,free)
        with (root/'budget.jsonl').open('a') as f:f.write(json.dumps(dict(utc=time.time(),files_bytes=files,owned_container_rw_bytes=rw,log_reservation_bytes=20*1024**2 if serverdir else 0,total_budget_bytes=used,free_bytes=free))+'\n')
    def run(name,argv,live=False):
        serverdir=root/(name+'-server') if live else None;measure()
        if live:argv=[sys.executable,'e2e/carla/runtime.py','--client-path',client,'--map','Town01','--quality','Epic','--name','juliafun-carla-diversity-20261022','--output',str(serverdir),'--']+argv
        start=time.monotonic()
        with (root/(name+'.log')).open('w') as log:
            child=subprocess.Popen(argv,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    measure(serverdir)
                    if time.monotonic()-start>1800:raise TimeoutError('fixed stage wall budget')
                    time.sleep(2)
                code=child.returncode
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=90)
                    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
        measure();stages.append(dict(stage=name,returncode=code));(root/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
        if code:raise RuntimeError(name+' failed; no restart or later fit')
        print(name+' complete',flush=True)
    julia=lambda *args:[a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_diversity.jl',*args]
    try:
        run('collection',julia('--action','collect','--catalog',str(root/'train-catalog.json'),'--client-path',client,'--checkpoint',str(driver),'--output',str(root/'collection')),True)
        run('selection',[sys.executable,'e2e/carla/freeze_diversity.py','--old-manifest',str(old/'run-v1'),'--new-data',str(root/'collection/data'),'--output',str(root/'selection')])
        run('fit',julia('--action','fit','--teacher-data',str(control/'run-v1/teacher-data'),'--dagger-data',str(control/'run-v1/dagger-data'),'--new-data',str(root/'collection/data'),'--checkpoint',str(initial),'--manifest-dir',str(root/'selection'),'--output',str(root/'fits')))
        results=tomli.loads((root/'fits/summary.toml').read_text())['results'];gate=benefit_gate(results)
        if gate:
            for arm in ('old_two','new_twelve'):
                command=[a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_spatial.jl','--action','evaluate','--checkpoint',str(root/'fits'/arm/'diagnostic-policy.jls'),'--catalog',str(root/'conditional-development-catalog.json'),'--client-path',client,'--cases','left_probe,right_probe','--seeds','790001,790002','--modes','normal,black,frozen,shuffle,speed_only,fixed','--output',str(root/('development-'+arm))]
                run('development-'+arm,command,True)
        outcome=dict(status='bounded_completed',fits=len(results),collected_episodes=12,offline_gate_passed=gate,conditional_closed_loop_episodes=24 if gate else 0,heldout=0,peak_accounted_new_bytes=peak,remaining_free_bytes=shutil.disk_usage(root).free,published=False,uploaded=False)
    except BaseException as exc:
        outcome=dict(status='stopped',error=type(exc).__name__+': '+str(exc),stages=stages,peak_accounted_new_bytes=peak,remaining_free_bytes=shutil.disk_usage(root).free,retried=False)
        (root/'outcome.json').write_text(json.dumps(outcome,indent=2)+'\n');raise
    (root/'outcome.json').write_text(json.dumps(outcome,indent=2)+'\n');print(json.dumps(outcome),flush=True)
if __name__=='__main__':main()
