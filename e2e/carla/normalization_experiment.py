#!/usr/bin/env python3
"""One fixed contrast transform, matched raw control, no held-out or extra fits."""
import argparse,copy,hashlib,json,os,pathlib,shutil,signal,subprocess,sys
from experiment_environment import archive_julia_environment
from runtime import run_owned_command,IMAGE
from spatial_experiment import catalogs
REPO=pathlib.Path(__file__).resolve().parents[2]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('client-path','road-evidence','control-evidence','spatial-evidence','diagnosis-evidence','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--julia',default=shutil.which('julia'));a=p.parse_args()
    if not a.julia:p.error('Julia executable required')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty')
    client=str(pathlib.Path(a.client_path).resolve());road=pathlib.Path(a.road_evidence).resolve();control=pathlib.Path(a.control_evidence).resolve()
    diagnosis=pathlib.Path(a.diagnosis_evidence).resolve();spatial=pathlib.Path(a.spatial_evidence).resolve();checkpoint=spatial/'run-v1/raw/policy.jls'
    import tomli
    assert tomli.loads((diagnosis/'episodes/metrics.toml').read_text())['completed']==4
    assert digest(checkpoint)==json.loads((diagnosis/'contract.json').read_text())['checkpoint_sha256']
    train=json.loads((road/'run-v1/train-catalog.json').read_text());_,_,development=catalogs(train)
    (root/'development-catalog.json').write_text(json.dumps(development,indent=2)+'\n')
    data=[control/'run-v1'/name for name in ('teacher-data','dagger-data')]
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),image=IMAGE,quality='Epic',dt=.05,
        diagnosis_contract_sha256=digest(diagnosis/'contract.json'),initial_checkpoint_sha256=digest(checkpoint),
        data_sha256={str(q/name):digest(q/name) for q in data for name in ('frames.csv','control.csv','dataset.toml')},
        training_samples=1306,new_training_images=0,max_fits=2,epochs_per_fit=16,lr=.0003,seed=48601,trainable_parameters=36626,
        intervention='fixed per-image/channel (x-mean)/max(std,.05)*.2+.5, clipped[0,1]; no fitted statistics or geometry',
        control='same raw CNN, complete corpus, initialization, sample order and exposure tensors',
        development_cases=[c['id'] for c in development['cases']],development_seeds=list(range(410001,410007)),development_episodes=78,max_steps=300,
        capability='normal6/6,left/right3/3,zero collision/invasion,>=each ablation/simple+2',
        specific_benefit='normalized capability passes and normal>=raw+2',heldout_episodes=0,publication=False,upload=False)
    sources=[q for parent,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in parent.glob(pattern)]+[REPO/'docs/CARLA_RIGHT_CURVE_STAGE.md']
    plan['sources']={str(q.relative_to(REPO)):digest(q) for q in sources}
    raw=(json.dumps(plan,indent=2,sort_keys=True)+'\n').encode();(root/'contract.json').write_bytes(raw);(root/'contract.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    for q in sources:
        target=root/'environment/source'/q.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(q,target)
    archive_julia_environment(REPO/'e2e',root/'environment')
    stages=[];env=dict(os.environ,OPENBLAS_NUM_THREADS='1',JULIA_NUM_THREADS='1')
    def run(name,argv,live=False):
        if shutil.disk_usage(root).free<40*1024**3:raise RuntimeError('40GiB disk floor')
        if live:argv=[sys.executable,'e2e/carla/runtime.py','--client-path',client,'--map','Town01','--quality','Epic','--output',str(root/(name+'-server')),'--']+argv
        with (root/(name+'.log')).open('w') as log:code=run_owned_command(argv,termination_timeout=60,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        stages.append(dict(stage=name,returncode=code));(root/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
        if code:raise RuntimeError(name+' failed; preserve evidence and stop')
        print(name+' completed',flush=True)
    failure=copy.deepcopy(development);failure['cases']=[dict(failure['cases'][0],id='center')];(root/'failure-catalog.json').write_text(json.dumps(failure,indent=2)+'\n')
    run('native-failures',[sys.executable,'e2e/carla/check_control_failures.py','--client-path',client,'--catalog',str(root/'failure-catalog.json'),'--output',str(root/'native-failures.json')],True)
    def julia(script,*args):return [a.julia,'--startup-file=no','--project=e2e','e2e/'+script,*args]
    for arm in ('raw','normalized'):
        run('train-'+arm,julia('run_carla_normalization.jl','--arm',arm,'--data',','.join(map(str,data)),'--checkpoint',str(checkpoint),'--output',str(root/arm)))
    assert (root/'raw/batch-audit.csv').read_bytes()==(root/'normalized/batch-audit.csv').read_bytes(),'source order/exposure mismatch'
    info={arm:tomli.loads((root/arm/'training.toml').read_text()) for arm in ('raw','normalized')}
    assert all(info['raw'][k]==info['normalized'][k] for k in ('initial_trainable_sha256','samples','epochs','seed','trainable_parameters'))
    frozen={arm:digest(root/arm/'policy.jls') for arm in info};(root/'frozen-models.json').write_text(json.dumps(frozen,indent=2)+'\n')
    for arm,model,modes in [('original',checkpoint,'normal'),('raw',root/'raw/policy.jls','normal,black,frozen,shuffle,speed_only,fixed'),('normalized',root/'normalized/policy.jls','normal,black,frozen,shuffle,speed_only,fixed')]:
        run('development-'+arm,julia('run_carla_spatial.jl','--action','evaluate','--checkpoint',str(model),'--catalog',str(root/'development-catalog.json'),
            '--client-path',client,'--cases',','.join(plan['development_cases']),'--seeds',','.join(map(str,plan['development_seeds'])),'--modes',modes,'--output',str(root/('development-'+arm))),True)
    assert all(digest(root/arm/'policy.jls')==sha for arm,sha in frozen.items()) and digest(checkpoint)==plan['initial_checkpoint_sha256']
    (root/'outcome.json').write_text(json.dumps(dict(status='finite_comparison_complete',fits=2,development_episodes=78,heldout_run=False,models=frozen),indent=2)+'\n')
    print('Budget exhausted; no post-evaluation fitting, retained runs, upload or publication',flush=True)
if __name__=='__main__':main()
