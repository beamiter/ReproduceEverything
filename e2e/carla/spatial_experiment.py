#!/usr/bin/env python3
"""Train-road curve capability and a single fixed feature gate; no retained runs."""
import argparse,csv,copy,hashlib,json,os,pathlib,shutil,signal,subprocess,sys
from experiment_environment import archive_julia_environment
from runtime import run_owned_command,IMAGE
REPO=pathlib.Path(__file__).resolve().parents[2]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def catalogs(train):
    curves={kind:next(c for c in train['cases'] if c['road']==13 and c['road_kind']==kind and c['id'].endswith('_center')) for kind in ('left','right')}
    diagnostic=copy.deepcopy(train);diagnostic['cases']=[];seeds=[]
    for kind,weather,seed in [('left','training',320028),('right','training',320025),('left','new',370001),('right','new',370002)]:
        diagnostic['cases'].append(dict(copy.deepcopy(curves[kind]),id=kind+'_'+weather+'_weather'));seeds.append(seed)
    development=copy.deepcopy(train);development['cases']=[]
    for kind in ('left','right'):
        for tag,offset,yaw in [('center',0.,0.),('left',-.25,-1.5),('right',.25,1.5)]:
            development['cases'].append(dict(copy.deepcopy(curves[kind]),id=kind+'_curve_'+tag,initial_offset_m=offset,initial_yaw_deg=yaw))
    return diagnostic,seeds,development

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('client-path','road-evidence','control-evidence','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--julia',default=shutil.which('julia'));a=p.parse_args()
    if not a.julia:p.error('Julia executable required')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty')
    road=pathlib.Path(a.road_evidence).resolve();control=pathlib.Path(a.control_evidence).resolve();client=str(pathlib.Path(a.client_path).resolve())
    checkpoint=control/'run-v1/desired/policy.jls';data=[control/'run-v1'/name for name in ('teacher-data','dagger-data')]
    train=json.loads((road/'run-v1/train-catalog.json').read_text());diagnostic,diagnostic_seeds,development=catalogs(train)
    assert train['map']=='Town01' and {c['road'] for c in development['cases']}=={13}
    for name,catalog in [('diagnostic',diagnostic),('development',development)]:
        (root/(name+'-catalog.json')).write_text(json.dumps(catalog,indent=2)+'\n')
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),image=IMAGE,quality='Epic',dt=.05,
        initial_checkpoint_sha256=digest(checkpoint),data_sha256={str(p/name):digest(p/name) for p in data for name in ('frames.csv','control.csv','dataset.toml')},
        curve_samples=1306,source_samples=7482,supervision='static desired held fixed in both arms',new_training_images=0,
        epochs_per_fit=16,max_fits=2,lr=.0003,seed=47401,trainable_parameters=36626,gate='fixed upper6/20 first-conv rows; mask nontrainable',
        diagnostic_cases=[c['id'] for c in diagnostic['cases']],diagnostic_seeds=diagnostic_seeds,
        development_cases=[c['id'] for c in development['cases']],development_seeds=list(range(380001,380007)),max_steps=300,development_episodes=78,
        capability_gate='normal6/6, left/right3/3, no collisions/invasions, >=each visual/simple baseline+2',
        gate_benefit='gated capability passes and gated normal >=raw normal+2; common gains not attributed to gate',
        heldout_episodes=0,video_upload=False,publication=False,
        catalog_sha256={name:digest(root/(name+'-catalog.json')) for name in ('diagnostic','development')})
    sources=[q for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)]+[REPO/'docs/CARLA_SPATIAL_STAGE.md']
    plan['sources']={str(q.relative_to(REPO)):digest(q) for q in sources};raw=(json.dumps(plan,sort_keys=True,indent=2)+'\n').encode()
    (root/'contract.json').write_bytes(raw);(root/'contract.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    for q in sources:
        target=root/'environment/source'/q.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(q,target)
    archive_julia_environment(REPO/'e2e',root/'environment')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',JULIA_NUM_THREADS='1');stages=[]
    def run(name,argv,live=False):
        if shutil.disk_usage(root).free<40*1024**3:raise RuntimeError('40GiB free disk floor')
        if live:argv=[sys.executable,'e2e/carla/runtime.py','--client-path',client,'--map','Town01','--quality','Epic','--output',str(root/(name+'-server')),'--']+argv
        with (root/(name+'.log')).open('w') as log:code=run_owned_command(argv,termination_timeout=60,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        stages.append(dict(stage=name,returncode=code));(root/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
        if code:raise RuntimeError(name+' failed; stop and preserve evidence')
        print(name+' completed',flush=True)
    def julia(*args):return [a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_spatial.jl',*args]
    def evaluate(name,model,catalog,seeds,modes):
        ids=[c['id'] for c in (diagnostic if catalog=='diagnostic' else development)['cases']]
        run(name,julia('--action','evaluate','--checkpoint',str(model),'--catalog',str(root/(catalog+'-catalog.json')),'--client-path',client,
            '--cases',','.join(ids),'--seeds',','.join(map(str,seeds)),'--modes',modes,'--output',str(root/name)),True)
    evaluate('diagnosis',checkpoint,'diagnostic',diagnostic_seeds,'normal')
    failure=copy.deepcopy(diagnostic);failure['cases']=[dict(failure['cases'][0],id='center')];(root/'failure-catalog.json').write_text(json.dumps(failure,indent=2)+'\n')
    run('native-failures',[sys.executable,'e2e/carla/check_control_failures.py','--client-path',client,'--catalog',str(root/'failure-catalog.json'),'--output',str(root/'native-failures.json')],True)
    for arm in ('raw','gated'):
        run('train-'+arm,julia('--action','train','--arm',arm,'--data',','.join(map(str,data)),'--checkpoint',str(checkpoint),'--output',str(root/arm)))
    assert (root/'raw/batch-audit.csv').read_bytes()==(root/'gated/batch-audit.csv').read_bytes(),'input batch mismatch'
    def summary(arm):
        with (root/arm/'summary.csv').open() as f:return next(csv.DictReader(f))
    first,second=summary('raw'),summary('gated')
    assert all(first[k]==second[k] for k in ('samples','parameters','initial_sha256','selection_sha256'))
    frozen={arm:digest(root/arm/'policy.jls') for arm in ('raw','gated')};(root/'frozen-models.json').write_text(json.dumps(frozen,indent=2)+'\n')
    evaluate('development-original',checkpoint,'development',plan['development_seeds'],'normal')
    for arm in ('raw','gated'):evaluate('development-'+arm,root/arm/'policy.jls','development',plan['development_seeds'],'normal,black,frozen,shuffle,speed_only,fixed')
    assert all(digest(root/arm/'policy.jls')==h for arm,h in frozen.items()) and digest(checkpoint)==plan['initial_checkpoint_sha256']
    (root/'outcome.json').write_text(json.dumps(dict(status='finite_train_road_stage_complete',fits=2,development_episodes=78,heldout_run=False,models=frozen),indent=2)+'\n')
    print('No new-road retained tests, post-evaluation fitting, upload or publication',flush=True)
if __name__=='__main__':main()
