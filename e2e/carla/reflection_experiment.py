#!/usr/bin/env python3
"""One frozen reflection-projection comparison; no sampling, uploads or publication."""
import argparse, hashlib, json, os, pathlib, shutil, signal, subprocess, time
try:
    import tomllib
except ImportError:
    import tomli as tomllib

REPO = pathlib.Path(__file__).resolve().parents[2]
JULIA = '/home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia'


def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def gate(results):
    control, candidate = (r['final']['development']['parts'] for r in results)
    decisions = {}
    for side in ('left', 'right'):
        a, b = control[side], candidate[side]
        decisions[side] = dict(
            enough_samples=a['samples'] == b['samples'] == 20,
            improvement_at_least_15_percent=b['steer_mae'] <= .85 * a['steer_mae'],
            steer_mae_at_most_04=b['steer_mae'] <= .04,
            steer_max_at_most_15=b['steer_max'] <= .15,
            drive_regression_at_most_02=b['drive_mae'] <= a['drive_mae'] + .02,
            obvious_wrong_sign_not_increased=b['obvious_wrong_sign'] <= a['obvious_wrong_sign'],
        )
    return dict(accepted=all(all(d.values()) for d in decisions.values()), decisions=decisions,
                development_identity='previously used DEV40 from four episodes; not independent test')


def freeze(base, root):
    if root.exists():
        raise ValueError('new study directory required; never overwrite old evidence')
    if shutil.disk_usage(base).free < 40 * 1024**3:
        raise RuntimeError('40GiB initial free-space gate')
    old = base / 'carla-causal-history-evidence/run-v1'
    paths = tomllib.loads((old / 'paths.toml').read_text())
    proof = json.loads((old / 'data-proof.json').read_text())
    assert proof['train_DEV_RGB_overlap'] == proof['train_DEV_episode_overlap'] == 0
    assert proof['current_manifest_unchanged'] and proof['label_max_delta'] == 0
    assert proof['all_source_camera_weather_physics_equal']
    assert digest(paths['checkpoint']) == '4a2fbf6a91af4ae9d772823c9840a92486d99209c0f0223ae9c70cb69d532614'
    # Validate the existing frozen provenance, not just the TRAIN filename.
    for f, h in zip(paths['input_paths'], paths['input_sha256']):
        if digest(f) != h:
            raise ValueError('frozen original provenance changed: ' + f)
    root.mkdir(parents=True)
    protocol = dict(version='reflection_projection_v1', status='FROZEN_BEFORE_TRAINING',
        base_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        hypothesis='a horizontal reflection constraint can reduce directional visual transfer bias; not assumed root cause',
        control='two identical current-RGB evaluations averaged',
        candidate='same network on current RGB and horizontal reflection; reflected steer negated, drive unchanged, left/right navigation swapped; average actions',
        intended_single_intervention='exact reflection projection in both training and inference',
        limitations='real RHT road textures, backgrounds and teacher trajectories are not assumed reflection-equivalent; the imposed inductive bias can be wrong',
        inputs=['current RGB', 'measured speed / 8', 'navigation one-hot'], GT_inputs=[],
        initializer_sha256=digest(paths['checkpoint']), initializer='existing failed multi-road fresh checkpoint; original successful models untouched',
        parameter_count_each=36626, same_initial_weights=True, same_initial_function=False,
        new_independent_TRAIN_images=0, unique_TRAIN_current=512, TRAIN_episodes=16,
        unique_DEV_current=40, DEV_episodes=4, development='fixed already-used complete-weather Town02 road17 DEV; not new test',
        views_per_sample=2, view_independence=False, new_history=False,
        batch=64, lr=.0003, order_seed=1731001, max_updates=800, max_shared_seconds=180,
        loss='original mean square of [1,.2]*(action-target); same fresh Adam, no augmentation/resampling',
        gate=dict(per_side_relative_steer_improvement=.15, per_side_steer_mae_max=.04,
                  per_side_steer_max=.15, drive_mae_regression_max=.02,
                  obvious_wrong_sign_not_increased=True, target_abs_gt=.02, prediction_abs_gt=.05),
        conditional_live=dict(normal_resets=8, design='two arms x left/right x two new reset seeds on already-used DEV roads',
            seed_base=1735101, order_seed=1735001, max_main_steps=200, max_prep_ticks=32,
            accept='candidate 4/4 strict goals and at least two more successes than control, no safety event',
            conditional_ablation_resets=20, modes=['black','frozen','shuffle','speed_only','fixed'],
            visual_gate='normal4/4; each visual ablation<=1/4; completion>=best simple+.20',
            weather='formal 14 fields from existing complete-weather contract, read back every frame',
            future_test=0, stage_wall_seconds=1800, teacher='initial preparation only, never main policy control'),
        max_new_bytes=2*1024**3, min_free_bytes=15*1024**3, heldout=0, pushed=False, uploaded=False)
    write(root / 'protocol.json', protocol)
    sources = [*sorted((REPO/'e2e').glob('*.jl')), *sorted((REPO/'e2e/carla').glob('*.py')),
               REPO/'e2e/Project.toml', REPO/'e2e/Manifest-v1.12.toml', REPO/'docs/CARLA_REFLECTION.md']
    inputs = [pathlib.Path(f) for f in paths['input_paths']] + [old/'paths.toml', old/'data-proof.json', root/'protocol.json']
    plan = dict(root=str(old), checkpoint=paths['checkpoint'], order_seed=1731001, max_updates=800,
                max_shared_seconds=180, input_paths=list(map(str, inputs)), input_sha256=list(map(digest, inputs)))
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in plan.items())+'\n')
    write(root/'contract.json', dict(inputs={str(f): digest(f) for f in inputs+[root/'paths.toml']},
        sources={str(f.relative_to(REPO)): digest(f) for f in sources}))
    (root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for f in sources:
        dest=root/'source'/f.relative_to(REPO);dest.parent.mkdir(parents=True, exist_ok=True);shutil.copy2(f,dest)
    print('Frozen: two arms, TRAIN512, used DEV40, at most800 paired updates/180 shared seconds; no new collection', flush=True)


def run(root):
    if (root/'fits').exists() or (root/'training-result.json').exists():
        raise ValueError('no repeated training')
    if digest(root/'contract.json') != (root/'contract.sha256').read_text().strip():
        raise ValueError('contract changed')
    contract=json.loads((root/'contract.json').read_text())
    for p,h in contract['inputs'].items():
        if digest(p)!=h: raise ValueError('input changed: '+p)
    for p,h in contract['sources'].items():
        if digest(REPO/p)!=h: raise ValueError('source changed: '+p)
    env=dict(os.environ,JULIA_DEPOT_PATH='/tmp/juliafun-depot:/home/ubuntu/.julia',JULIA_PKG_OFFLINE='true',
             JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    peak=0;start=time.monotonic()
    with (root/'training.log').open('w') as log:
        child=subprocess.Popen([JULIA,'--startup-file=no','--project=e2e','e2e/run_carla_reflection_fit.jl',
            '--plan',str(root/'paths.toml'),'--output',str(root/'fits')],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                used=sum(p.stat().st_size for p in root.parent.rglob('*') if p.is_file());free=shutil.disk_usage(root).free;peak=max(peak,used)
                with (root/'budget.jsonl').open('a') as f:f.write(json.dumps(dict(utc=time.time(),new_bytes=used,free_bytes=free))+'\n')
                if used>2*1024**3 or free<15*1024**3 or time.monotonic()-start>600:
                    raise RuntimeError('frozen disk or stage wall budget')
                time.sleep(2)
            result=dict(exit=child.returncode,wall_seconds=time.monotonic()-start,peak_new_bytes=peak)
        finally:
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=15)
                except subprocess.TimeoutExpired: child.kill();child.wait(timeout=5)
    write(root/'training-result.json',result)
    if result['exit']:
        raise RuntimeError('training failed; inspect before any retry')
    summary=tomllib.loads((root/'fits/summary.toml').read_text())
    analysis=gate(summary['results']);analysis.update(training=result,paired_updates=summary['paired_updates'],
        optimization_seconds=summary['optimization_seconds'],new_live_resets=0,heldout=0)
    write(root/'offline-analysis.json',analysis)
    print(json.dumps(analysis),flush=True)


if __name__=='__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--action',choices=['freeze','run'],required=True)
    a.add_argument('--base',default='..');a.add_argument('--output',required=True);o=a.parse_args()
    root=pathlib.Path(o.output).resolve()
    if o.action=='freeze': freeze(pathlib.Path(o.base).resolve(),root)
    else: run(root)
