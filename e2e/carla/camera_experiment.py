#!/usr/bin/env python3
"""Finite camera repeatability audit; diagnostic profiles never replace evaluation defaults."""
import argparse,hashlib,json,os,pathlib,shutil,signal,subprocess,sys,copy
from experiment_environment import archive_julia_environment
from runtime import IMAGE,run_owned_command
from camera_metrics import planned_runs
REPO=pathlib.Path(__file__).resolve().parents[2]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('client-path','checkpoint','catalog','reference','probe','output'):p.add_argument('--'+n,required=True)
    p.add_argument('--julia',default=shutil.which('julia'));a=p.parse_args()
    if not a.julia:p.error('Julia executable required')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty')
    probe=pathlib.Path(a.probe).resolve();sdk=json.loads(probe.read_text())
    assert sdk['server_version']==sdk['client_version']=='0.9.16' and sdk['camera']['enable_postprocess_effects']['modifiable']
    model=pathlib.Path(a.checkpoint).resolve();catalog_path=pathlib.Path(a.catalog).resolve();reference=pathlib.Path(a.reference).resolve();client=str(pathlib.Path(a.client_path).resolve())
    catalog=json.loads(catalog_path.read_text());assert catalog['map']=='Town01' and [c['id'] for c in catalog['cases']]==['left_center','right_center'] and all(c['command']==2 and c['road']==13 for c in catalog['cases'])
    schedule=planned_runs()
    (root/'schedule.toml').write_text(''.join('\n[[runs]]\ncase_id="'+r['case_id']+'"\nprofile="'+r['profile']+'"\nrepetition='+str(r['repetition'])+'\n' for r in schedule))
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),image=IMAGE,quality='Epic',dt=.05,
        checkpoint_sha256=digest(model),probe_sha256=digest(probe),catalog_sha256=digest(catalog_path),schedule_sha256=digest(root/'schedule.toml'),
        reference_sha256={case:digest(reference/('normal-'+case)/'trace.csv') for case in ('left_center','right_center')},
        schedule=schedule,seeds=[420001,420002],max_actions=40,warmup_captures=28,episodes=24,fits=0,heldout=0,upload=False,publication=False,
        profile_scope='2x2 cloudiness0/postprocessfalse, single-factor edges only; diagnostic conditions,not formal driving evaluation',
        observed_match=dict(position_m=1e-5,rotation_deg=1e-4,velocity=1e-5,image_world_timestamp=1e-6),
        exact='all corresponding raw BGRA and decoded RGB hashes equal across every within-profile repeat pair, with measured conditions matching',
        near=dict(rgb_mse=1e-5,p99_abs_dn=2,mean_per_action=.005,max_per_action=.02),
        unknown_conditions=['absolute simulation/platform time differ','engine exposure/sky/foliage/render history not fully exposed'])
    sources=[q for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)]+[REPO/'docs/CARLA_CAMERA_STAGE.md']
    plan['sources']={str(q.relative_to(REPO)):digest(q) for q in sources};raw=(json.dumps(plan,indent=2,sort_keys=True)+'\n').encode()
    (root/'contract.json').write_bytes(raw);(root/'contract.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    for q in sources:
        target=root/'environment/source'/q.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(q,target)
    archive_julia_environment(REPO/'e2e',root/'environment')
    stages=[];env=dict(os.environ,OPENBLAS_NUM_THREADS='1',JULIA_NUM_THREADS='1')
    def run(name,argv):
        if shutil.disk_usage(root).free<40*1024**3:raise RuntimeError('40GiB disk floor')
        argv=[sys.executable,'e2e/carla/runtime.py','--client-path',client,'--map','Town01','--quality','Epic','--output',str(root/(name+'-server')),'--']+argv
        with (root/(name+'.log')).open('w') as log:code=run_owned_command(argv,termination_timeout=60,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        stages.append(dict(stage=name,returncode=code));(root/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
        if code:raise RuntimeError(name+' failed; preserve state, do not automatically repeat')
        print(name+' completed',flush=True)
    failure=copy.deepcopy(catalog);failure['cases']=[dict(failure['cases'][0],id='center')];(root/'failure-catalog.json').write_text(json.dumps(failure,indent=2)+'\n')
    run('native-failures',[sys.executable,'e2e/carla/check_control_failures.py','--client-path',client,'--catalog',str(root/'failure-catalog.json'),'--output',str(root/'native-failures.json')])
    run('camera-repeats',[a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_camera.jl','--checkpoint',str(model),'--catalog',str(catalog_path),'--reference',str(reference),
        '--client-path',client,'--schedule',str(root/'schedule.toml'),'--output',str(root/'episodes')])
    assert digest(model)==plan['checkpoint_sha256']
    (root/'outcome.json').write_text(json.dumps(dict(status='finite_camera_repeatability_complete',episodes=24,fits=0,heldout=False),indent=2)+'\n')
    print('No further configurations,training,retained tests,upload or publication',flush=True)
if __name__=='__main__':main()
