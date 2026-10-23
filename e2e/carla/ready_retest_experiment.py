#!/usr/bin/env python3
"""Separate12-case shadow retest, released only by successful v2 calibration."""
import argparse,hashlib,json,pathlib,random,shutil,subprocess,sys,signal
from state_probe_experiment import REPO,digest,write_json,probe_catalog,run


def freeze(root,base,calibration,road,matched,client,julia):
    if not json.loads((calibration/'native-audit.json').read_text())['acceptance']:
        raise ValueError('calibration gate failed; retest prohibited')
    if digest(calibration/'contract.json')!=(calibration/'contract.sha256').read_text().strip():raise ValueError('calibration contract changed')
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('new empty output required')
    original=road/'train-catalog.json';catalog=probe_catalog(json.loads(original.read_text()))
    for c in catalog['cases']:
        c['target_offset_m']=c['initial_offset_m'];c['target_yaw_deg']=c['initial_yaw_deg'];c['initial_offset_m']=0.;c['initial_yaw_deg']=0.
    catalog['cases'].sort(key=lambda c:c['id']);random.Random(935000).shuffle(catalog['cases']);write_json(root/'catalog.json',catalog)
    inputs=[original,root/'catalog.json',calibration/'native-audit.json',calibration/'contract.json']
    paths=dict(catalog=str(root/'catalog.json'),case_ids=[c['id'] for c in catalog['cases']],seeds=list(range(935001,935013)))
    for arm in ('old_two','new_six'):
        checkpoint=matched/'fits'/arm/'diagnostic-policy.jls';paths[arm+'_checkpoint']=str(checkpoint);inputs.append(checkpoint)
    paths.update(input_paths=list(map(str,inputs)),input_sha256=[digest(p) for p in inputs]);(root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    plan=json.loads((base/'contract.json').read_text())
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_READY_RETEST.md']
    plan.update(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        version='measured_ready_retest_v2',initialization='same passed v2 preparation,<=32ticks;ready requires3free captures. Failedready reset retains0main/0shadow;teacher only afterready,<=100mainsteps',
        calibration_gate=str(calibration/'native-audit.json'),calibration_passed=True,
        case_ids=paths['case_ids'],seeds=paths['seeds'],order_seed=935000,catalog=str(root/'catalog.json'),
        max_post_warmup_actions_per_reset=132,max_teacher_steps_per_reset=100,max_preparation_ticks_per_reset=32,
        max_source_observations=1200,max_camera_captures=1920,max_online_model_forwards=2400,
        container='juliafun-carla-ready-retest-v2-20261022',client=str(client),julia=julia,
        inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print('Frozen12resets,<=32prep+100mainsteps;ready-gated teacher+two shadows,not policy driving',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['freeze','run']);p.add_argument('--output',required=True)
    for k in ('base','calibration','road','matched','client','julia'):p.add_argument('--'+k)
    a=p.parse_args();root=pathlib.Path(a.output).resolve()
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if a.action=='freeze':
        if not all(getattr(a,k) for k in ('base','calibration','road','matched','client','julia')):p.error('freeze source paths required')
        freeze(root,*[pathlib.Path(getattr(a,k)).resolve() for k in ('base','calibration','road','matched','client')],a.julia)
    else:
        contract=json.loads((root/'contract.json').read_text())
        if not contract.get('calibration_passed') or not json.loads(pathlib.Path(contract['calibration_gate']).read_text())['acceptance']:raise ValueError('no calibration release')
        run(root,prepared=True)
