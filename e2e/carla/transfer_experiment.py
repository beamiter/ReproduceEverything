#!/usr/bin/env python3
"""Bounded paired transfer diagnosis, optional matched augmentation; no held-out runs."""
import argparse,csv,hashlib,json,os,pathlib,shutil,signal,subprocess,sys
from experiment_environment import archive_julia_environment
from runtime import run_owned_command
from transfer_diagnostics import analyze
REPO=pathlib.Path(__file__).resolve().parents[2]

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('client-path','road-evidence','baseline','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--julia',default=shutil.which('julia'));a=p.parse_args()
    if not a.julia:p.error('Julia executable required')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty')
    road=pathlib.Path(a.road_evidence).resolve();client=str(pathlib.Path(a.client_path).resolve())
    baseline=pathlib.Path(a.baseline).resolve();models=[baseline,road/'run-v1/model-1/policy.jls',road/'run-v1/model-2/policy.jls']
    development=road/'scenarios-final/development-catalog.json';validation=road/'run-v1/validation-catalog.json';train=road/'run-v1/train'
    dev=json.loads(development.read_text());val=json.loads(validation.read_text())
    assert dev['map']==val['map']=='Town01'
    assert {(c['road'],c['lane']) for c in dev['cases']}=={(1,-1),(2,-1),(13,1),(13,-1)}
    assert {(c['road'],c['lane']) for c in val['cases']}=={(10,-1),(20,1),(14,-1)}
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        plan_document=digest(REPO/'docs/CARLA_TRANSFER_DIAGNOSIS.md'),model_sha256=[digest(m) for m in models],
        development_catalog_sha256=digest(development),validation_catalog_sha256=digest(validation),
        train_manifest_sha256=digest(train/'frames.csv'),train_metadata_sha256=digest(train/'dataset.toml'),
        diagnostic_episodes=12,diagnostic_max_steps=240,weather_seeds=[260001,260101,260002,260102,260003,260103,260004,260104],
        state_match=dict(route_s=.005,cte=.005,heading_deg=.05,speed=.01,teacher_steer=.002),
        appearance_gate=dict(mean_abs_delta=.03,fraction_ge_05=.3,min_routes=2),max_fits=2,epochs_per_fit=12,lr=.0002,
        training_seed=41501,color_gain=[.6,1.4],color_offset=[-.08,.08],new_dagger_episodes=0,
        validation_seed_base=280000,validation_cases=6,max_validation_episodes=48,heldout_episodes=0,
        gate='normal >=4/6; >=1 per straight/left/right; zero collisions; normal >= each visual ablation and simple baseline +2',
        policy_inputs=['native RGB64x40','measured ground speed','navigation intent2'],quality='Epic',dt=.05,
        same_architecture=True,video_upload=False,publication=False)
    sources=[q for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)]+[REPO/'docs/CARLA_TRANSFER_DIAGNOSIS.md']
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
        if code:raise RuntimeError(name+' failed; stop later stages, see local evidence')
        print(name+' completed',flush=True)
    def julia(script,*options):return [a.julia,'--startup-file=no','--project=e2e','e2e/'+script,*options]
    run('pipeline-audit',julia('audit_carla_transfer.jl','--data',str(train),'--checkpoint',str(models[1]),'--output',str(root/'pipeline-audit.toml')))
    run('paired-diagnosis',julia('run_carla_transfer_diagnostics.jl','--catalog',str(development),'--client-path',client,
        '--checkpoints',','.join(map(str,models)),'--cases',','.join(c['id'] for c in dev['cases']),'--output',str(root/'diagnostics')),True)
    diagnostic=analyze(root/'diagnostics');(root/'diagnosis.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    print(json.dumps(diagnostic['appearance']),flush=True)
    if not diagnostic['appearance']['gate_passed']:
        (root/'outcome.json').write_text(json.dumps(dict(status='diagnosis_only_appearance_gate_not_met',fits=0,heldout_run=False),indent=2)+'\n');return
    for arm in ('control','color'):
        run('train-'+arm,julia('train_carla_transfer.jl','--arm',arm,'--data',str(train),'--checkpoint',str(models[1]),'--output',str(root/arm)))
    if (root/'control/batch-audit.csv').read_bytes()!=(root/'color/batch-audit.csv').read_bytes():raise RuntimeError('training order/exposure mismatch; no validation')
    frozen={arm:digest(root/arm/'policy.jls') for arm in ('control','color')};(root/'frozen-models.json').write_text(json.dumps(frozen,indent=2)+'\n')
    def evaluate(name,checkpoint,modes):
        run(name,julia('run_carla_road.jl','--action','evaluate','--catalog',str(validation),'--client-path',client,
            '--port','25200','--cases',','.join(c['id'] for c in val['cases']),'--seed-base','280000','--output',str(root/name),
            '--checkpoint',str(checkpoint),'--modes',modes),True)
    evaluate('validation-original',models[1],'normal')
    evaluate('validation-control',root/'control/policy.jls','normal')
    evaluate('validation-color',root/'color/policy.jls','normal,black,frozen,shuffle,speed_only,fixed')
    assert all(digest(root/arm/'policy.jls')==value for arm,value in frozen.items())
    (root/'outcome.json').write_text(json.dumps(dict(status='finite_experiment_complete',fits=2,heldout_run=False,validation_episodes=48,models=frozen),indent=2)+'\n')
    print('No held-out evaluation, post-validation fitting, publication or upload',flush=True)
if __name__=='__main__':main()
