#!/usr/bin/env python3
"""Bounded actual-CARLA route experiment, no image or simulator fallback.
Requires the already installed official wheel, Docker GPU runtime and cached image.
Does not install, pull, upload or modify the host configuration.
"""
import argparse,hashlib,json,os,pathlib,shutil,subprocess,sys,signal
from runtime import run_owned_command

REPO=pathlib.Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--client-path',required=True);p.add_argument('--output',required=True)
    p.add_argument('--julia',default=shutil.which('julia'));p.add_argument('--test-map',default='Town02')
    p.add_argument('--quality',choices=['Low','Epic'],default='Epic')
    p.add_argument('--epochs',type=int,default=24);p.add_argument('--rounds',type=int,default=2)
    a=p.parse_args()
    def interrupt(*_):raise KeyboardInterrupt('route experiment interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    if not a.julia or not 1<=a.epochs<=24 or not 1<=a.rounds<=4:p.error('Julia, <=24 epochs and <=4 rounds required')
    if a.test_map=='Town01':p.error('test map must be separate from training')
    root=pathlib.Path(a.output).resolve()
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty; never overwrite or silently resume a frozen test')
    client=str(pathlib.Path(a.client_path).resolve())
    env=dict(os.environ,JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    log=[]
    def run(name,argv,mapname=None):
        if shutil.disk_usage(root).free<40*1024**3:raise RuntimeError('less than 40GiB free; stopped before next stage')
        if mapname:
            argv=[sys.executable,str(REPO/'e2e/carla/runtime.py'),'--client-path',client,'--map',mapname,
                  '--quality',a.quality,'--output',str(root/(name+'-server')),'--']+argv
        with (root/(name+'.log')).open('w') as out:
            code=run_owned_command(argv,termination_timeout=60,cwd=REPO,env=env,stdout=out,stderr=subprocess.STDOUT)
        log.append(dict(stage=name,returncode=code))
        (root/'stages.json').write_text(json.dumps(log,indent=2)+'\n')
        if code:raise RuntimeError(name+' failed; see local log, no later stage executed')
        print(name+' completed',flush=True)
    roles=[('train','Town01',41000),('validation','Town02',51000),('test',a.test_map,61000)]
    def julia(action,role,town,seed,output,extra=()):
        cat=root/(role+'-catalog.json')
        cases=','.join(c['id'] for c in json.loads(cat.read_text())['cases'])
        return [a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_route.jl','--action',action,
            '--client-path',client,'--port','25200','--map',town,'--catalog',str(cat),'--cases',cases,
            '--seed-base',str(seed),'--output',str(output)]+list(extra)
    for role,town,seed in roles:
        catcmd=[sys.executable,'e2e/carla/build_route_catalog.py','--client-path',client,
            '--output',str(root/(role+'-catalog.json'))]
        if role=='test' and town=='Town02':catcmd+=['--exclude-catalog',str(root/'validation-catalog.json')]
        run('catalog-'+role,catcmd,town)
        run('oracle-'+role,julia('oracle',role,town,seed,root/('oracle-'+role)),town)
    # Oracle preflight checks feasibility only, never neural fitting or selection.
    # Header parsing avoids adding a TOML dependency to the Python bridge.
    for role,_,_ in roles:
        header=(root/('oracle-'+role)/'metrics.toml').read_text().split('[[results]]')[0]
        fields=dict(line.split(' = ',1) for line in header.splitlines() if ' = ' in line)
        if fields.get('successes')!='4' or fields.get('completed')!='4':
            raise RuntimeError('oracle could not complete all four routes on '+role+'; contract not frozen, training not started')
    catalogs={role:json.loads((root/(role+'-catalog.json')).read_text()) for role,_,_ in roles}
    roads={role:sorted({p['road'] for c in cat['cases'] for p in c['points']}) for role,cat in catalogs.items()}
    if a.test_map=='Town02' and set(roads['validation']) & set(roads['test']):raise RuntimeError('validation/test roads overlap')
    hashes={role:hashlib.sha256((root/(role+'-catalog.json')).read_bytes()).hexdigest() for role,_,_ in roles}
    source_hashes={str(path.relative_to(REPO)):hashlib.sha256(path.read_bytes()).hexdigest()
        for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for path in folder.glob(pattern)}
    contract=dict(source_sha256=source_hashes,repo_base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),format=1,maps={role:town for role,town,_ in roles},roads=roads,catalog_sha256=hashes,
        quality=a.quality,dt=.05,max_steps=600,epochs=a.epochs,rounds=a.rounds,max_train_frames=6000,
        attempts=1,policy_inputs=['RGB 64x40','ground speed','left/straight/right intent'],
        seed_bases={role:seed for role,_,seed in roles},
        clear_and_blocked_share_seed=True,settling_ticks=28,
        signals='fixed green, no NPC traffic, not a road-rule benchmark',
        success='route arc AND goal pose AND corridor AND no collision; stop goal also low speed held 10 ticks and clearance',
        test_frozen_before_training=True,new_video_upload=False)
    raw=(json.dumps(contract,indent=2,sort_keys=True)+'\n').encode()
    (root/'frozen-contract.json').write_bytes(raw)
    (root/'frozen-contract.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    environment=root/'environment';environment.mkdir()
    for name in ('Project.toml','Manifest.toml'):
        source=REPO/'e2e'/name
        if source.exists():shutil.copy2(source,environment/name)
    for role,town,seed in roles[:2]:
        extra=['--rounds',str(a.rounds if role=='train' else 1)]
        run('collect-'+role,julia('collect',role,town,seed,root/role,extra),town)
    train=[a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_route.jl','--action','train',
        '--data',str(root/'train'),'--epochs',str(a.epochs),'--output',str(root/'model')]
    run('train-model',train)
    # One fixed checkpoint, no test-driven retry, even when validation fails.
    checkpoint=str(root/'model/policy.jls')
    for role,town,seed in roles[1:]:
        modes='normal' if role=='validation' else 'normal,black,frozen,shuffle,speed_only,fixed'
        run('evaluate-'+role,julia('evaluate',role,town,seed,root/('evaluate-'+role),
            ['--checkpoint',checkpoint,'--modes',modes]),town)
    for role,digest in hashes.items():
        if hashlib.sha256((root/(role+'-catalog.json')).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('frozen catalog changed')
    for name,digest in source_hashes.items():
        if hashlib.sha256((REPO/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('experiment source changed: '+name)
    print('Finished actual CARLA route experiment; all videos local: '+str(root),flush=True)


if __name__=='__main__':main()
