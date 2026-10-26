#!/usr/bin/env python3
"""Frozen single-loss comparison. No simulator, collection, publication or restarts."""
import argparse, json, os, pathlib, re, shutil, signal, subprocess, time
try:
    import tomllib
except ImportError:
    import tomli as tomllib
from reflection_experiment import digest, gate, write, JULIA
REPO=pathlib.Path(__file__).resolve().parents[2]


def freeze(base, root):
    if root.exists():raise ValueError('new output required')
    if shutil.disk_usage(base).free<15*1024**3:raise RuntimeError('15GiB free-space gate')
    preflight=root.parent/'preflight.log'
    if not preflight.exists() or not re.search(r'one loss intervention, same inference\s*\|\s*16\s+16\b',preflight.read_text()):
        raise ValueError('CPU/loss/gradient preflight did not pass; no fitting')
    previous=base/'carla-reflection-evidence/run-v1';paths=tomllib.loads((previous/'paths.toml').read_text())
    contract=json.loads((previous/'contract.json').read_text());original=json.loads((previous/'protocol.json').read_text())
    for f,h in contract['inputs'].items():
        if digest(f)!=h:raise ValueError('original frozen input changed: '+f)
    for f,h in contract['sources'].items():
        if digest(REPO/f)!=h:raise ValueError('original source changed: '+f)
    if digest(paths['checkpoint'])!='4a2fbf6a91af4ae9d772823c9840a92486d99209c0f0223ae9c70cb69d532614':
        raise ValueError('initializer changed')
    root.mkdir(parents=True)
    protocol=dict(version='separate_branch_supervision_v1',status='FROZEN_BEFORE_TRAINING',
        base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        hypothesis='separate branch action targets may regularize the antisymmetric solution; branch MAE reduction or common-mode removal alone is not success',
        arms=['mean_only','separate'],same_model_and_inference='ReflectionDrivingPolicy(projected=true);post-tanh steer difference/2 and drive sum/2 in BOTH arms',
        control_loss='original reflection_loss: mean(square(W*((a+b)/2-y)))',
        candidate_loss='0.5*(mean(square(W*(a-y)))+mean(square(W*(b-y))))',
        identity='candidate=control+mean(square(W*(a-b)))/4;no tunable additional coefficient',
        W=[1.,.2],input=['current RGB','measured speed /8','navigation one-hot'],GT_inputs=[],
        initialization='identical raw4a weights and projected inference,independent fresh Adam states;not failed c821 warmstart',
        parameter_count=36626,TRAIN=512,TRAIN_episodes=16,used_DEV=40,DEV_episodes=4,
        development_identity='same repeatedly used Town02 road17 DEV; selection bias,not independent or blind generalization',
        batch=64,lr=.0003,order_seed=1731001,max_updates=800,max_shared_seconds=180,max_process_seconds=600,
        sampling='same frozen current slots and two views in each arm;no new augmentation,history,resampling or collection',
        acceptance_gate=original['gate'],comparison='final composed actions vs matched mean-only control,not branch MAE alone',
        previous_control_check='same mean-only loss/data/order should reproduce prior frozen projected arm;compare without optimizing on reference outputs',
        CARLA=0,conditional_auto_CARLA=False,heldout=0,additional_fits=0,seed_search=False,
        max_new_bytes=64*1024**2,min_free_bytes=15*1024**3,pushed=False,uploaded=False)
    write(root/'protocol.json',protocol)
    inputs=[pathlib.Path(f) for f in paths['input_paths']]+[previous/'contract.json',previous/'fits/summary.toml',previous/'protocol.json',preflight,root/'protocol.json']
    inputs += [previous/'fits/reflection'/f for f in ('diagnostic-policy.jls','train-predictions.f32','development-predictions.f32')]
    plan=dict(root=paths['root'],checkpoint=paths['checkpoint'],order_seed=1731001,max_updates=800,max_shared_seconds=180,
        previous_projected_fit=str(previous/'fits/reflection'),input_paths=list(map(str,inputs)),input_sha256=list(map(digest,inputs)))
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in plan.items())+'\n')
    sources=[*sorted((REPO/'e2e').glob('*.jl')),*sorted((REPO/'e2e/carla').glob('*.py')),
             REPO/'e2e/Project.toml',REPO/'e2e/Manifest-v1.12.toml',REPO/'docs/CARLA_BRANCH_SUPERVISION.md']
    write(root/'contract.json',dict(inputs={str(f):digest(f) for f in inputs+[root/'paths.toml']},sources={str(f.relative_to(REPO)):digest(f) for f in sources}))
    (root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for f in sources:
        d=root/'source'/f.relative_to(REPO);d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,d)
    print('Frozen loss-only comparison: same projection,TRAIN512/usedDEV40,800 updates each/180 shared seconds,no automatic CARLA',flush=True)


def run(root):
    if (root/'fits').exists() or (root/'training-result.json').exists():raise ValueError('no restart or repeated fitting')
    if digest(root/'contract.json')!=(root/'contract.sha256').read_text().strip():raise ValueError('contract changed')
    c=json.loads((root/'contract.json').read_text())
    for f,h in c['inputs'].items():
        if digest(f)!=h:raise ValueError('input changed: '+f)
    for f,h in c['sources'].items():
        if digest(REPO/f)!=h:raise ValueError('source changed: '+f)
    env=dict(os.environ,JULIA_DEPOT_PATH='/tmp/juliafun-depot:/home/ubuntu/.julia',JULIA_PKG_OFFLINE='true',JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    start=time.monotonic();peak=0;result=None
    with (root/'training.log').open('w') as log:
        child=subprocess.Popen([JULIA,'--startup-file=no','--project=e2e','e2e/run_carla_branch_fit.jl','--plan',str(root/'paths.toml'),'--output',str(root/'fits')],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                used=sum(f.stat().st_size for f in root.parent.rglob('*') if f.is_file());free=shutil.disk_usage(root).free;peak=max(peak,used)
                with (root/'budget.jsonl').open('a') as f:f.write(json.dumps(dict(utc=time.time(),bytes=used,free_bytes=free))+'\n')
                if used>64*1024**2 or free<15*1024**3 or time.monotonic()-start>600:raise RuntimeError('frozen resource/process budget;stop')
                time.sleep(2)
            result=dict(exit=child.returncode,wall_seconds=time.monotonic()-start,peak_new_bytes=peak,restarts=0)
        except BaseException as e:
            result=dict(exit=None,error=type(e).__name__+': '+str(e),wall_seconds=time.monotonic()-start,peak_new_bytes=peak,restarts=0)
            raise
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
            if result is not None:write(root/'training-result.json',result)
    if result['exit']:raise RuntimeError('training or CPU contract failed;no automatic retry')
    s=tomllib.loads((root/'fits/summary.toml').read_text())
    adapted=[dict(final=dict(development=r['final']['development']['composed'])) for r in s['results']]
    analysis=gate(adapted)
    analysis.update(training=result,paired_updates=s['paired_updates'],optimization_seconds=s['optimization_seconds'],CARLA=0,
        decision='report gate result only; no automatic simulation in either outcome',heldout=0)
    write(root/'offline-analysis.json',analysis);print(json.dumps(analysis),flush=True)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',choices=['freeze','run'],required=True);p.add_argument('--base',default='..');p.add_argument('--output',required=True);a=p.parse_args()
    if a.action=='freeze':freeze(pathlib.Path(a.base).resolve(),pathlib.Path(a.output).resolve())
    else:run(pathlib.Path(a.output).resolve())
