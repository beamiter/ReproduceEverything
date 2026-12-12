#!/usr/bin/env python3
"""Finite supervision-contract diagnosis and dual-target comparison; no publication."""
import argparse,csv,hashlib,json,os,pathlib,shutil,signal,subprocess,sys,copy
from experiment_environment import archive_julia_environment
from runtime import run_owned_command,IMAGE
from control_diagnostics import analyze_diagnosis,audit_dataset
REPO=pathlib.Path(__file__).resolve().parents[2]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def summary(path):
    with (path/'summary.csv').open() as f:return {k:int(v) for k,v in next(csv.DictReader(f)).items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('client-path','road-evidence','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--julia',default=shutil.which('julia'));a=p.parse_args()
    if not a.julia:p.error('Julia executable required')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty')
    road=pathlib.Path(a.road_evidence).resolve();client=str(pathlib.Path(a.client_path).resolve());checkpoint=road/'run-v1/model-1/policy.jls'
    paths={role:road/'run-v1'/(role+'-catalog.json') for role in ('train','validation')};paths['development']=road/'scenarios-final/development-catalog.json'
    catalogs={k:json.loads(v.read_text()) for k,v in paths.items()}
    assert all(c['map']=='Town01' for c in catalogs.values())
    assert {(c['road'],c['lane']) for c in catalogs['development']['cases']}=={(1,-1),(2,-1),(13,1),(13,-1)}
    assert {(c['road'],c['lane']) for c in catalogs['validation']['cases']}=={(10,-1),(20,1),(14,-1)}
    assert len(catalogs['train']['cases'])==30 and {c['road'] for c in catalogs['train']['cases']}=={1,2,4,6,13}
    centers=[c['id'] for c in catalogs['train']['cases'] if c['id'].endswith('_center')]
    dagger=centers+['left_thirteen_reverse_left','right_thirteen_forward_right']
    assert len(dagger)==12 and all(x in {c['id'] for c in catalogs['train']['cases']} for x in dagger)
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),image=IMAGE,quality='Epic',dt=.05,
        checkpoint_sha256=digest(checkpoint),catalog_sha256={k:digest(v) for k,v in paths.items()},
        diagnostic_cases=[c['id'] for c in catalogs['development']['cases']],diagnostic_episodes=8,diagnostic_max_steps=100,
        virtual_histories=[-.3,0.,.3],virtual_every_steps=20,diagnostic_seed_base=340000,
        improvement_gate='at least two curve cases virtual span >=.1; real curve learner desired-vs-recommendation difference>=.05 in >=20% frames',
        teacher_episodes=30,teacher_max_steps=300,teacher_seed_base=320000,dagger_cases=dagger,dagger_max_steps=100,dagger_seed_base=321000,
        max_native_training_frames=9000,max_fits=2,epochs_per_fit=16,lr=.0003,training_seed=46201,
        sampling='same complete native-frame pool every epoch, no replacement',photometric_augmentation=True,color_augmentation=False,
        policy_inputs=['native RGB64x40','measured ground speed','navigation intent2'],supervision_arms=['rate_limited','desired'],
        validation_cases=[c['id'] for c in catalogs['validation']['cases']],validation_seed_base=350000,validation_episodes=48,heldout_episodes=0,
        acceptance='normal>=4/6, >=1 per straight/left/right, zero collision; >=matched control+2 and >=each visual/simple baseline+2',
        upload=False,publication=False)
    sources=[q for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)]+[REPO/'docs/CARLA_CONTROL_CONTRACT.md']
    plan['sources']={str(q.relative_to(REPO)):digest(q) for q in sources}
    raw=(json.dumps(plan,sort_keys=True,indent=2)+'\n').encode();(root/'contract.json').write_bytes(raw);(root/'contract.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    for q in sources:
        target=root/'environment/source'/q.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(q,target)
    archive_julia_environment(REPO/'e2e',root/'environment')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',JULIA_NUM_THREADS='1');stages=[]
    def run(name,argv,live=False):
        if shutil.disk_usage(root).free<40*1024**3:raise RuntimeError('40GiB free disk floor')
        if live:argv=[sys.executable,'e2e/carla/runtime.py','--client-path',client,'--map','Town01','--quality','Epic','--output',str(root/(name+'-server')),'--']+argv
        with (root/(name+'.log')).open('w') as log:code=run_owned_command(argv,termination_timeout=60,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        stages.append(dict(stage=name,returncode=code));(root/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
        if code:raise RuntimeError(name+' failed; stop later stages, preserve evidence')
        print(name+' completed',flush=True)
    def julia(script,*args):return [a.julia,'--startup-file=no','--project=e2e','e2e/'+script,*args]
    def collect(name,action,role,ids):
        run(name,julia('run_carla_control_contract.jl','--action',action,'--catalog',str(paths[role]),'--client-path',client,
            '--cases',','.join(ids),'--checkpoint',str(checkpoint),'--output',str(root/name)),True)
    collect('diagnostics','diagnose','development',plan['diagnostic_cases'])
    diagnosis=analyze_diagnosis(root/'diagnostics',plan['diagnostic_cases']);(root/'diagnosis.json').write_text(json.dumps(diagnosis,indent=2)+'\n')
    print(json.dumps({k:diagnosis[k] for k in ('frames_verified','curved_learner_frames','curved_learner_fraction_difference_ge_05','improvement_gate')}),flush=True)
    failure=copy.deepcopy(catalogs['train']);failure['cases']=[dict(failure['cases'][0],id='center')]
    (root/'failure-catalog.json').write_text(json.dumps(failure,indent=2)+'\n')
    run('native-failures',[sys.executable,'e2e/carla/check_control_failures.py','--client-path',client,'--catalog',str(root/'failure-catalog.json'),'--output',str(root/'native-failures.json')],True)
    if not diagnosis['improvement_gate']:
        (root/'outcome.json').write_text(json.dumps(dict(status='diagnosis_gate_not_met',fits=0,heldout_run=False),indent=2)+'\n');return
    collect('teacher-data','teacher','train',[c['id'] for c in catalogs['train']['cases']])
    if summary(root/'teacher-data')['successes']!=30:raise RuntimeError('teacher feasibility failure; no fit')
    collect('dagger-data','dagger','train',dagger)
    audits={}
    for name in ('teacher-data','dagger-data'):
        data,episodes=audit_dataset(root/name);audits[name]=dict(frames=len(data),episodes=len(episodes),control_csv_sha256=digest(root/name/'control.csv'),frames_csv_sha256=digest(root/name/'frames.csv'))
    if sum(v['frames'] for v in audits.values())>9000:raise RuntimeError('native training frame budget exceeded')
    (root/'data-audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    for arm in ('rate_limited','desired'):
        run('train-'+arm,julia('run_carla_control_contract.jl','--action','train','--data',str(root/'teacher-data')+','+str(root/'dagger-data'),
            '--target',arm,'--checkpoint',str(checkpoint),'--output',str(root/arm)))
    assert (root/'rate_limited/batch-audit.csv').read_bytes()==(root/'desired/batch-audit.csv').read_bytes(),'batch/exposure mismatch'
    frozen={arm:digest(root/arm/'policy.jls') for arm in ('rate_limited','desired')};(root/'frozen-models.json').write_text(json.dumps(frozen,indent=2)+'\n')
    def evaluate(name,model,modes):
        run(name,julia('run_carla_road.jl','--action','evaluate','--catalog',str(paths['validation']),'--client-path',client,'--port','25200',
            '--cases',','.join(plan['validation_cases']),'--seed-base','350000','--checkpoint',str(model),'--modes',modes,'--output',str(root/name)),True)
    evaluate('validation-original',checkpoint,'normal')
    evaluate('validation-control',root/'rate_limited/policy.jls','normal')
    evaluate('validation-desired',root/'desired/policy.jls','normal,black,frozen,shuffle,speed_only,fixed')
    assert all(digest(root/arm/'policy.jls')==h for arm,h in frozen.items()) and digest(checkpoint)==plan['checkpoint_sha256']
    (root/'outcome.json').write_text(json.dumps(dict(status='finite_comparison_complete',fits=2,heldout_run=False,validation_episodes=48,models=frozen),indent=2)+'\n')
    print('Finite budget completed; no retained tests, post-validation fit, publication or upload',flush=True)
if __name__=='__main__':main()
