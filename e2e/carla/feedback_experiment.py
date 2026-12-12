#!/usr/bin/env python3
"""Frozen-model feedback diagnosis only; no fitting, held-out tests or publication."""
import argparse,copy,hashlib,json,os,pathlib,shutil,signal,subprocess,sys
from experiment_environment import archive_julia_environment
from runtime import run_owned_command,IMAGE
from feedback_metrics import MODES
REPO=pathlib.Path(__file__).resolve().parents[2]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('client-path','checkpoint','catalog','replay-summary','output'):p.add_argument('--'+n,required=True)
    p.add_argument('--julia',default=shutil.which('julia'));a=p.parse_args()
    if not a.julia:p.error('Julia executable required')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty')
    import tomli
    replay=pathlib.Path(a.replay_summary).resolve();r=tomli.loads(replay.read_text())
    if r['frames']!=1247 or any(x['maximum_action_difference']>2e-6 for x in r['episodes']):raise ValueError('existing offline/online replay prerequisite failed')
    model=pathlib.Path(a.checkpoint).resolve();client=str(pathlib.Path(a.client_path).resolve());catalog=json.loads(pathlib.Path(a.catalog).read_text())
    assert catalog['map']=='Town01' and [c['id'] for c in catalog['cases']]==['left_center','right_center'] and all(c['road']==13 and c['command']==2 for c in catalog['cases'])
    (root/'catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),image=IMAGE,quality='Epic',dt=.05,
        checkpoint_sha256=digest(model),replay_summary_sha256=digest(replay),catalog_sha256=digest(root/'catalog.json'),modes=list(MODES),seeds=[420001,420002],max_steps=240,episodes=18,
        model_inputs=['native or intervened RGB64x40','measured speed','navigation2'],fits=0,new_training_frames=0,heldout_episodes=0,
        recorded_replay='normal requests until reference exhaustion or safety stop; no repeating final command',
        teacher_pulse='recorded normal requests1-30,teacher31-50,policy51+;not pure visual',
        teacher_shadow='teacher all steps;policy outputs only logged',
        prefix_equivalence='audit actual controls,state proxies and pixels;seed is not proof',publication=False,upload=False)
    sources=[q for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)]+[REPO/'docs/CARLA_FEEDBACK_STAGE.md']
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
        if code:raise RuntimeError(name+' failed;stop, preserve evidence,do not rerun')
        print(name+' completed',flush=True)
    failure=copy.deepcopy(catalog);failure['cases']=[dict(failure['cases'][0],id='center')];(root/'failure-catalog.json').write_text(json.dumps(failure,indent=2)+'\n')
    run('native-failures',[sys.executable,'e2e/carla/check_control_failures.py','--client-path',client,'--catalog',str(root/'failure-catalog.json'),'--output',str(root/'native-failures.json')])
    run('diagnostics',[a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_feedback.jl','--checkpoint',str(model),'--catalog',str(root/'catalog.json'),'--client-path',client,'--output',str(root/'episodes')])
    assert digest(model)==plan['checkpoint_sha256']
    (root/'outcome.json').write_text(json.dumps(dict(status='finite_feedback_diagnosis_complete',fits=0,episodes=18,heldout_run=False),indent=2)+'\n')
    print('No training,automatic fixes,retained tests,upload or publication',flush=True)
if __name__=='__main__':main()
