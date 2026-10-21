#!/usr/bin/env python3
"""Road/map-disjoint curve experiment. No installation, upload or test-driven fitting."""
import argparse,csv,hashlib,json,os,pathlib,shutil,signal,sys,subprocess
from runtime import run_owned_command
from build_road_stage import SPLITS,HISTORICAL_DEVELOPMENT_ROADS
REPO=pathlib.Path(__file__).resolve().parents[2]
def read_summary(root):
    with (root/'summary.csv').open() as f:return {k:int(v) for k,v in next(csv.DictReader(f)).items()}
def validate_road_splits(catalogs):
    roles=('train','validation','road_test','map_test')
    roadsets={role:{(d['map'],q['road']) for c in d['cases'] for q in c['points']} for role,d in catalogs.items()}
    for i,role in enumerate(roles):
        for other in roles[i+1:]:
            if roadsets[role]&roadsets[other]:raise RuntimeError('physical road overlap '+role+'/'+other)
    if ('Town01',0) in set.union(*roadsets.values()):raise RuntimeError('old single-road retained task reused')
    forbidden={2,6,14,18,252,283,383}
    if any(t=='Town02' and r in forbidden for t,r in roadsets['map_test']):raise RuntimeError('old strict-v3 retained roads reused')
    dev={(t,r) for t,r,_ in SPLITS['development']} | HISTORICAL_DEVELOPMENT_ROADS
    if (roadsets['road_test'] | roadsets['map_test']) & dev:raise RuntimeError('development road reused as pristine held-out road')
    return roadsets

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--client-path',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True)
    p.add_argument('--catalog-root');p.add_argument('--julia',default=shutil.which('julia'));a=p.parse_args()
    if not a.julia:p.error('Julia executable required')
    def interrupt(*_):raise KeyboardInterrupt('road experiment interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty')
    client=str(pathlib.Path(a.client_path).resolve());baseline=pathlib.Path(a.baseline).resolve()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',JULIA_NUM_THREADS='1');stages=[]
    def run(name,argv,mapname=None):
        if shutil.disk_usage(root).free<40*1024**3:raise RuntimeError('40GiB free disk floor')
        if mapname:argv=[sys.executable,'e2e/carla/runtime.py','--client-path',client,'--map',mapname,'--quality','Epic','--output',str(root/(name+'-server')),'--']+argv
        with (root/(name+'.log')).open('w') as log:code=run_owned_command(argv,termination_timeout=60,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        stages.append(dict(stage=name,returncode=code));(root/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
        if code:raise RuntimeError(name+' failed; see saved evidence; later stages not run')
        print(name+' completed',flush=True)
    if a.catalog_root:
        for role in SPLITS:shutil.copy2(pathlib.Path(a.catalog_root)/(role+'-catalog.json'),root/(role+'-catalog.json'))
    else:
        for town in ('Town01','Town02'):
            run('inventory-'+town,[sys.executable,'e2e/carla/road_inventory.py','--client-path',client,'--output',str(root/(town+'-tail-inventory.json'))],town)
        run('build-scenarios',[sys.executable,'e2e/carla/build_road_stage.py','--inventory-root',str(root),'--output',str(root)])
    roles=('train','validation','road_test','map_test');catalogs={role:json.loads((root/(role+'-catalog.json')).read_text()) for role in roles}
    roadsets=validate_road_splits(catalogs)
    source_paths=[q for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)]
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        roadsets={k:sorted(v) for k,v in roadsets.items()},catalog_sha256={r:hashlib.sha256((root/(r+'-catalog.json')).read_bytes()).hexdigest() for r in roles},
        baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),seeds=dict(train=220000,validation=230000,road_test=240000,map_test=250000,dagger=221000),
        max_fits=2,epochs=24,lr=.0005,max_unique_train_frames=9000,max_dagger_episodes=12,max_dagger_steps=100,
        gate='>=4/6 validation successes and >=1 per straight/left/right, no collisions',
        model='same native-RGB CNN; warm start from frozen single-road model; train-only exposure jitter, no reflection',
        quality='Epic',dt=.05,max_steps=600,control_transport='batch',teacher='rear-axle pursuit, rear offset1.4m, lookahead>=3.5m',
        policy_inputs=['native RGB64x40','ground speed','follow-road intent2'],evaluation=catalogs['train']['evaluation'],
        heldout_scope='same-map unseen straight roads only; same-map curves not covered; separate unseen-map straight/left/right',
        sources={str(q.relative_to(REPO)):hashlib.sha256(q.read_bytes()).hexdigest() for q in source_paths},video_upload=False)
    raw=(json.dumps(contract,sort_keys=True,indent=2)+'\n').encode();(root/'contract.json').write_bytes(raw);(root/'contract.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    archive=root/'environment/source'
    for path in source_paths:
        target=archive/path.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    for name in ('Project.toml','Manifest.toml'):
        path=REPO/'e2e'/name
        if path.exists():shutil.copy2(path,root/'environment'/name)
    def command(action,role,out,extra=(),cases=None,seed=None):
        d=catalogs[role];ids=','.join(c['id'] for c in d['cases']) if cases is None else ','.join(cases)
        return [a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_road.jl','--action',action,'--catalog',str(root/(role+'-catalog.json')),
            '--client-path',client,'--port','25200','--cases',ids,'--seed-base',str(seed if seed is not None else contract['seeds'][role]),'--output',str(root/out)]+list(extra)
    run('collect',command('collect','train','train'),catalogs['train']['map'])
    summary=read_summary(root/'train')
    if summary['successes']!=len(catalogs['train']['cases']):raise RuntimeError('teacher failed some training cases; data kept, fitting not started')
    run('oracle-validation',command('evaluate','validation','oracle-validation',['--modes','teacher']),catalogs['validation']['map'])
    if read_summary(root/'oracle-validation')['successes']!=6:raise RuntimeError('validation teacher feasibility failed')
    data=str(root/'train');previous=baseline;selected=None
    for attempt in (1,2):
        model='model-'+str(attempt)
        run('train-'+str(attempt),[a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_road.jl','--action','train-road','--data',data,'--checkpoint',str(previous),'--epochs','24','--output',str(root/model)])
        checkpoint=root/model/'policy.jls';previous=checkpoint
        run('validation-'+str(attempt),command('evaluate','validation','validation-'+str(attempt),['--checkpoint',str(checkpoint),'--modes','normal']),catalogs['validation']['map'])
        summary=read_summary(root/('validation-'+str(attempt)))
        if summary['successes']>=4 and min(summary[k] for k in ('straight','left','right'))>=1 and summary['collisions']==0:selected=checkpoint;break
        if attempt==1:
            centers=[c['id'] for c in catalogs['train']['cases'] if c['id'].endswith('_center')]
            others=[c['id'] for c in catalogs['train']['cases'] if c['road_kind']!='straight' and not c['id'].endswith('_center')]
            ids=(centers+others)[:12]
            run('dagger',command('dagger','train','dagger',['--checkpoint',str(checkpoint)],cases=ids,seed=221000),catalogs['train']['map']);data+=','+str(root/'dagger')
    if selected is None:
        frozen=dict(status='validation_failed_after_budget',test_run=False,last_checkpoint=str(previous),checkpoint_sha256=hashlib.sha256(previous.read_bytes()).hexdigest())
        (root/'outcome.json').write_text(json.dumps(frozen,indent=2)+'\n')
        run('validation-audit',command('evaluate','validation','validation-audit',['--checkpoint',str(previous),'--modes','normal,black,frozen,shuffle,speed_only,fixed']),catalogs['validation']['map'])
        print('Validation failed within budget; held-out roads/maps NOT RUN',flush=True);return
    frozen=dict(checkpoint=str(selected),checkpoint_sha256=hashlib.sha256(selected.read_bytes()).hexdigest(),contract_sha256=hashlib.sha256(raw).hexdigest())
    (root/'frozen-model.json').write_text(json.dumps(frozen,indent=2)+'\n')
    for role in ('road_test','map_test'):
        run(role,command('evaluate',role,role,['--checkpoint',str(selected),'--modes','normal,black,frozen,shuffle,speed_only,fixed']),catalogs[role]['map'])
    assert hashlib.sha256(selected.read_bytes()).hexdigest()==frozen['checkpoint_sha256']
    (root/'outcome.json').write_text(json.dumps(dict(status='completed',test_run=True,**frozen),indent=2)+'\n')
    print('Road/map experiment finished; no post-test fitting, videos local',flush=True)
if __name__=='__main__':main()
