#!/usr/bin/env python3
"""Pre-frozen single-road experiment with at most two fits and one train-only DAgger."""
import argparse,hashlib,json,os,pathlib,shutil,signal,subprocess,sys
from runtime import run_owned_command
REPO=pathlib.Path(__file__).resolve().parents[2]

def scenarios():
    def make(id,offset=0.,yaw=0.):return dict(id=id,initial_offset_m=offset,initial_yaw_deg=yaw)
    train=[make('center'),make('left_small',-.25),make('right_small',.25),make('left',-.5),make('right',.5),
        make('yaw_left',yaw=-2),make('yaw_right',yaw=2),make('yaw_left_large',yaw=-4),make('yaw_right_large',yaw=4),
        make('out_left',-.5,-3),make('out_right',.5,3),make('in_left',-.5,3),make('in_right',.5,-3)]
    validation=[make('center'),make('left',-.45),make('right',.45),make('yaw_left',yaw=-3),make('yaw_right',yaw=3),make('out_left',-.45,-2.5),make('out_right',.45,2.5)]
    test=[make('center'),make('left',-.6),make('right',.6),make('yaw_left',yaw=-3.5),make('yaw_right',yaw=3.5),
        make('out_left',-.6,-3),make('out_right',.6,3),make('in_left',-.6,3),make('in_right',.6,-3)]
    return dict(train=train,validation=validation,test=test)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--client-path',required=True);p.add_argument('--output',required=True)
    p.add_argument('--julia',default=shutil.which('julia'));p.add_argument('--road-catalog',required=True)
    a=p.parse_args()
    if not a.julia:p.error('Julia executable required')
    def interrupt(*_):raise KeyboardInterrupt('experiment interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty')
    client=str(pathlib.Path(a.client_path).resolve());groups=scenarios();catalog=json.loads(pathlib.Path(a.road_catalog).read_text())
    original=next(c for c in catalog['cases'] if c['id']=='clear_straight');points=[q for q in original['points'] if q['road']==0 and q['s']<=36.1]
    if len(points)<16 or points[-1]['s']<32:raise RuntimeError('required single-road 30m goal unavailable')
    for role,cases in groups.items():
        manifest=dict(format=1,map='Town01',control_transport='batch',cases=[dict(c,points=points,goal_s=30.,kind='clear',command=2) for c in cases])
        (root/(role+'-catalog.json')).write_text(json.dumps(manifest,indent=2)+'\n')
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),groups=groups,
        seeds=dict(train=100000,validation=110000,test=120000),map='Town01',road=0,lane=-1,goal_m=30.,dt=.05,max_steps=600,
        max_fits=2,epochs_per_fit=24,max_unique_train_frames=6000,max_dagger_episodes=8,max_dagger_steps=100,
        validation_gate='7/7 successful with recovery, no collisions/corridor exits',max_test_runs=1,
        modes=['normal','black','frozen','shuffle','speed_only','fixed'],quality='Epic',control_transport='batch',
        flip_augmentation=False,inputs=['native RGB64x40','ground speed','straight intent'],
        success='progress>=28m AND goal<=2.5m AND abs(cte)<=.3m AND heading<=3deg AND recovered AND safe',
        recovery='abs(cte)<=.15m AND heading<=2deg for 10 consecutive ticks',video_upload=False,
        sources={str(q.relative_to(REPO)):hashlib.sha256(q.read_bytes()).hexdigest() for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)})
    raw=(json.dumps(contract,sort_keys=True,indent=2)+'\n').encode();(root/'contract.json').write_bytes(raw);(root/'contract.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    env=dict(os.environ,JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');stages=[]
    def run(name,argv,server=False):
        if shutil.disk_usage(root).free<40*1024**3:raise RuntimeError('40GiB free disk floor')
        if server:argv=[sys.executable,'e2e/carla/runtime.py','--client-path',client,'--map','Town01','--quality','Epic','--output',str(root/(name+'-server')),'--']+argv
        with (root/(name+'.log')).open('w') as log:code=run_owned_command(argv,termination_timeout=60,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        stages.append(dict(stage=name,returncode=code));(root/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
        if code:raise RuntimeError(name+' failed; see log; no later stage executed')
        print(name+' completed',flush=True)
    def command(action,role,output,extra=(),cases=None):
        ids=','.join(c['id'] for c in groups[role]) if cases is None else ','.join(cases)
        return [a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_recovery.jl','--action',action,'--catalog',str(root/(role+'-catalog.json')),
            '--client-path',client,'--port','25200','--cases',ids,'--seed-base',str(contract['seeds'][role]),'--output',str(root/output)]+list(extra)
    # Teacher feasibility is checked on train/validation only; new test images untouched.
    for role in ('train','validation'):
        run('oracle-'+role,command('evaluate',role,'oracle-'+role,['--modes','teacher']),True)
        header=(root/('oracle-'+role)/'metrics.toml').read_text().split('[[results]]')[0]
        fields=dict(line.split(' = ',1) for line in header.splitlines() if ' = ' in line)
        if fields.get('successes')!=str(len(groups[role])):raise RuntimeError('teacher feasibility failed on '+role+'; training not started')
    run('collect',command('collect','train','train'),True)
    data=str(root/'train');best=None
    for attempt in (1,2):
        extra=['--data',data,'--epochs','24']
        if best:extra+=['--checkpoint',str(root/best/'policy.jls')]
        model='model-'+str(attempt);run('train-'+str(attempt),command('train','train',model,extra))
        run('validation-'+str(attempt),command('evaluate','validation','validation-'+str(attempt),['--checkpoint',str(root/model/'policy.jls'),'--modes','normal']),True)
        # Parse fixed TOML header without adding Python dependencies.
        header=(root/('validation-'+str(attempt))/'metrics.toml').read_text().split('[[results]]')[0]
        fields=dict(line.split(' = ',1) for line in header.splitlines() if ' = ' in line)
        best=model
        if fields.get('successes')=='7' and fields.get('recoveries')=='7':break
        if attempt==1:
            ids=['left','right','yaw_left_large','yaw_right_large','out_left','out_right','in_left','in_right']
            # Different train episode seeds from the initial teacher dataset.
            cmd=command('dagger','train','dagger',['--checkpoint',str(root/model/'policy.jls')],cases=ids)
            pos=cmd.index('--seed-base');cmd[pos+1]='101000'
            run('dagger',cmd,True);data+=','+str(root/'dagger')
    else:
        (root/'outcome.json').write_text(json.dumps(dict(status='validation_failed_after_budget',test_run=False,last_model=best),indent=2)+'\n')
        print('Validation gate failed after two fits; new held-out set NOT RUN',flush=True);return
    checkpoint=root/best/'policy.jls';frozen=dict(model=best,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),contract_sha256=hashlib.sha256(raw).hexdigest())
    (root/'frozen-model.json').write_text(json.dumps(frozen,indent=2)+'\n')
    run('test',command('evaluate','test','test',['--checkpoint',str(checkpoint),'--modes',','.join(contract['modes'])]),True)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=frozen['checkpoint_sha256']:raise RuntimeError('frozen checkpoint changed')
    (root/'outcome.json').write_text(json.dumps(dict(status='completed',test_run=True,**frozen),indent=2)+'\n')
    print('Bounded recovery experiment finished; videos local only',flush=True)
if __name__=='__main__':main()
