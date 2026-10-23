#!/usr/bin/env python3
"""Release only the development/visual/test stages frozen before center training."""
import argparse,copy,json,pathlib,random,shutil,subprocess,signal
from state_probe_experiment import REPO,IMAGE,digest,write_json,run


def choose_arm(control,fresh):
    return 'fresh' if fresh['accepted'] else 'control' if control['accepted'] else None


def select(study):
    if (study/'selection.json').exists():raise ValueError('selection already fixed')
    reports={arm:json.loads((study/('screen-'+arm)/'native-analysis.json').read_text()) for arm in ('control','fresh')}
    chosen=choose_arm(reports['control'],reports['fresh'])
    hashes={a:digest(study/'fits'/a/'diagnostic-policy.jls') for a in reports}
    value=dict(selected=chosen,checkpoint_sha256=hashes,rule='predefined fresh if6/6normal else control if6/6elseSTOP',development={a:dict(accepted=r['accepted'],counts=r['counts'],summary=r['summary']) for a,r in reports.items()})
    write_json(study/'selection.json',value);print(json.dumps(value),flush=True)


def freeze(study,phase,arm,client):
    original=json.loads((study/'contract.json').read_text());future=json.loads((study/'future-evaluation.json').read_text())
    assert digest(study/'contract.json')==(study/'contract.sha256').read_text().strip()
    for p,h in original['inputs'].items():assert digest(p)==h,p
    if json.loads((study/'training-outcome.json').read_text())['exit']!=0:raise ValueError('completed training required')
    if phase=='screen':
        if arm not in ('control','fresh'):raise ValueError('one fixed arm required')
        name='screen-'+arm;kind='screen';source=study/'development-catalog.json';modes=['normal'];repeat=1;seeds=future['development']['seeds'];order_seed=future['development']['order_seed']
    else:
        selection=json.loads((study/'selection.json').read_text());selected=selection['selected']
        if selected is None:raise ValueError('normal development failed;no additional evaluation')
        if digest(study/'fits'/selected/'diagnostic-policy.jls')!=selection['checkpoint_sha256'][selected]:raise ValueError('selected weights changed')
        arm=selected;name=phase;kind=phase
        if phase=='test':
            if not json.loads((study/'visual/native-analysis.json').read_text())['accepted']:raise ValueError('visual development gate failed;no test')
            checkpoint=study/'fits'/arm/'diagnostic-policy.jls';visual=json.loads((study/'visual/contract.json').read_text());assert digest(checkpoint)==visual['inputs'][str(checkpoint)]
            source=study/'test-catalog.json';modes=future['new_frozen_test']['modes'];repeat=future['new_frozen_test']['repeats'];seeds=future['new_frozen_test']['case_seeds'];order_seed=1007100
        elif phase=='visual':source=study/'development-catalog.json';modes=future['visual_validation']['modes'];repeat=1;seeds=future['development']['seeds'];order_seed=1006200
        else:raise ValueError('unknown phase')
    root=study/name;root.mkdir(exist_ok=True)
    if any(root.iterdir()):raise ValueError('new evaluation output required')
    catalog=json.loads(source.read_text());episodes=[];index=0
    for c in catalog['cases']:
        for rep in range(repeat):
            seed=seeds[index];index+=1
            for mode in modes:episodes.append(dict(case=c['id'],side=c['side'],condition=c['condition'],mode=mode,seed=seed,repeat=rep+1))
    random.Random(order_seed).shuffle(episodes);count=len(episodes);assert count in (6,36,72);catalog['study_max_resets']=count;write_json(root/'catalog.json',catalog)
    checkpoint=study/'fits'/arm/'diagnostic-policy.jls';inputs=[study/'contract.json',study/'future-evaluation.json',source,checkpoint,root/'catalog.json',study/'fits/summary.toml']
    if phase!='screen':inputs +=[study/'selection.json',study/'screen-control/native-analysis.json',study/'screen-fresh/native-analysis.json']
    if phase=='test':inputs +=[study/'visual/contract.json',study/'visual/native-analysis.json']
    paths=dict(catalog=str(root/'catalog.json'),checkpoint=str(checkpoint),case_ids=[e['case'] for e in episodes],seeds=[e['seed'] for e in episodes],modes=[e['mode'] for e in episodes],sides=[e['side'] for e in episodes],conditions=[e['condition'] for e in episodes],sidecar_path=str(REPO/'e2e/carla/study_policy_sidecar.py'),input_paths=list(map(str,inputs)),input_sha256=[digest(p) for p in inputs])
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_CENTER_STUDY_EVALUATION.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),version='center-study-'+name,evaluation_kind=kind,arm=arm,episodes=episodes,max_resets=count,
        definitions_frozen_before_training=str(study/'future-evaluation.json'),model_driving=True,teacher_main_actions=0,
        evaluation=catalog['evaluation'],max_preparation_ticks=32,max_main_steps=200,max_source_observations=count*200,
        max_online_model_forwards=sum(e['mode'] in ('normal','black','frozen','shuffle') for e in episodes)*200,max_camera_captures=count*260,
        acceptance=future['development']['gate'] if phase=='screen' else future['visual_validation']['gate'] if phase=='visual' else future['new_frozen_test']['gate'],
        client=str(client),julia=original['julia'],container='juliafun-carla-center-'+name+'-20261022',image=IMAGE,quality='Epic',map='Town01',ports=[25200,25201],
        max_new_bytes=2147483648,min_free_bytes=16106127360,space_accounting='whole task evidence folder+owned runtime+20MiBreserve',training=0,heldout=int(phase=='test'),published=False,uploaded=False,
        limitations='knownTRAIN road13two directions,fixedweather,emptytraffic,artificialteacher startup;new initial lateral conditions/episode resets,not unseen-road or mapgeneralization',
        inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print(json.dumps(dict(frozen=name,arm=arm,resets=count,checkpoint_sha256=digest(checkpoint),sources_frozen=True)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['freeze','run','select']);p.add_argument('--study',required=True);p.add_argument('--phase',choices=['screen','visual','test']);p.add_argument('--arm',choices=['control','fresh']);p.add_argument('--client');a=p.parse_args();study=pathlib.Path(a.study).resolve();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if a.action=='select':select(study)
    elif a.action=='freeze':freeze(study,a.phase,a.arm,pathlib.Path(a.client).resolve())
    else:
        name='screen-'+a.arm if a.phase=='screen' else a.phase
        run(study/name,policy=True,budget_root=study.parent)
