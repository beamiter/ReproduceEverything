#!/usr/bin/env python3
"""Six independent TRAIN learner rollouts to cover accumulated control error."""
import argparse,json,pathlib,random,shutil,subprocess,signal
from state_probe_experiment import REPO,IMAGE,digest,write_json,run


def freeze(root,teacher,study,client):
    if json.loads((study/'selection.json').read_text())['selected'] is not None:raise ValueError('this diagnostic follows the failed strict screen')
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('new empty output required')
    checkpoint=study/'fits/fresh/diagnostic-policy.jls';expected=json.loads((study/'screen-fresh/contract.json').read_text())['inputs'][str(checkpoint)];assert digest(checkpoint)==expected
    catalog=json.loads((teacher/'catalog.json').read_text());catalog['purpose']='train_center_dagger';catalog['cases'].sort(key=lambda c:c['id']);random.Random(1008000).shuffle(catalog['cases']);write_json(root/'catalog.json',catalog)
    inputs=[teacher/'analysis.json',root/'catalog.json',checkpoint,study/'selection.json',study/'future-evaluation.json']
    paths=dict(catalog=str(root/'catalog.json'),checkpoint=str(checkpoint),case_ids=[c['id'] for c in catalog['cases']],seeds=list(range(1008101,1008107)),input_paths=list(map(str,inputs)),input_sha256=[digest(p) for p in inputs]);(root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_CENTER_DAGGER.md']
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),version='center_dagger_train_v1',
        hypothesis='small prediction errors may accumulate into learner states underrepresented by teacher trajectories;new learner-state supervision can be tested without development-frame training',
        case_ids=paths['case_ids'],seeds=paths['seeds'],logical_split='TRAIN,original teacher initialconditions(-.1,0,.1),not usedDEV(-.075,.025,.075) or newTEST',
        generator='frozen v1fresh5/6diagnostic model;not promoted as stable;actual learner main controls,no teacher corrections',
        label='current actual RGB/speed/nav -> shadow teacher raw/static/rate-limited;labels never enter model;actual requested/applied learner controls separately recorded',
        max_resets=6,max_preparation_ticks=32,max_main_steps=200,max_source_observations=1200,max_online_model_forwards=1200,max_camera_captures=1560,
        acceptance='all6ready,>=24source observations each,zero collisions,source/action/teacher-target/native/RGB/model-replay checks;learner failures retained,goals not required for TRAIN DAgger data',
        next_learning='separate freeze:both512unique,left/right256;teacher384common+128teacher control vs128learner replacement(64/side);same5/6initialweights,sharedslots,800updates/180s,no current training',
        client=str(client),julia=json.loads((study/'contract.json').read_text())['julia'],container='juliafun-carla-center-dagger-train-v1-20261022',image=IMAGE,quality='Epic',map='Town01',ports=[25200,25201],
        max_new_bytes=2147483648,min_free_bytes=16106127360,training=0,heldout=0,published=False,uploaded=False,inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',contract);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print('Frozen6TRAINlearner resets,<=32prep+200main,teacher labels only,nooptimization',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['freeze','run']);p.add_argument('--output',required=True);p.add_argument('--teacher');p.add_argument('--study');p.add_argument('--client');a=p.parse_args();root=pathlib.Path(a.output).resolve();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if a.action=='freeze':freeze(root,*[pathlib.Path(getattr(a,k)).resolve() for k in ('teacher','study','client')])
    else:run(root,policy=True,budget_root=root.parent,program='e2e/run_carla_center_dagger.jl',audit_script='e2e/carla/analyze_center_dagger.py')
