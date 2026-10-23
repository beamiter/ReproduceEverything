#!/usr/bin/env python3
"""Frozen known-weight,untrained-road evaluation;never optimization or collection for TRAIN."""
import argparse,copy,csv,json,pathlib,random,shutil,subprocess,signal
try:import tomllib as tomli
except ImportError:import tomli
from state_probe_experiment import REPO,IMAGE,digest,write_json,run as policy_run
from safety_event_experiment import run as native_run
from center_teacher_experiment import audit as teacher_audit


def make_catalog(inventory,reference):
    catalog=copy.deepcopy(reference);catalog['cases']=[];catalog['quality_max_resets']=4
    for road,lane in ((14,-1),(14,1),(12,-1),(12,1)):
        r=next(x for x in inventory['roads'] if x['road']==road and x['lane']==lane)
        points=copy.deepcopy(r['extended_points'] if r['kind']!='straight' else r['points'])
        if r['kind']=='straight':
            start=(r['length']-36)/2;points=[p for p in points if start<=p['s']<=start+36.1];first=points[0]['s']
            for p in points:p['s']-=first
            goal=30.
        else:goal=points[-1]['s']-4
        name=('fourteen' if road==14 else 'twelve')+('_forward' if lane<0 else '_reverse');kind=r['kind']
        catalog['cases'].append(dict(id='unseen_'+kind+'_'+name,kind='clear',road_kind=kind,road=road,lane=lane,points=points,goal_s=goal,command=2,
            initial_offset_m=0.,initial_yaw_deg=0.,target_offset_m=0.,target_yaw_deg=0.,probe_spawn_s=3.5,bounded_landing=True,probe_stage='early',probe_heading='negative',readiness_profile='center',side=kind,condition=name,
            geometry=dict(length=r['length'],total_turn_deg=r['total_turn_deg'],max_curvature=r['max_curvature'],tail_roads=r['tail_roads'])))
    return catalog


def snapshot(root,plan,inputs):
    plan['base_sha']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_UNSEEN_ROADS.md']
    plan.update(inputs={str(p):digest(p) for p in inputs},sources={str(p.relative_to(REPO)):digest(p) for p in sources});write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)


def freeze(root,base,client):
    if root.exists():raise ValueError('new empty study directory required')
    root.mkdir(parents=True);old=base/'carla-ready-evidence';study=old/'center-learning-v2';checkpoint=study/'fits/fresh/diagnostic-policy.jls';assert digest(checkpoint)=='00727d52ee032069dbddca0a395981e766776b732387dc08cfc8059fa87a2113'
    initial=base/'carla-scale-evidence/initialization/initialization.toml';assert tomli.loads(initial.read_text())['pretrained'] is False
    matched=base/'carla-matched-evidence/run-v1/contract.json';m=json.loads(matched.read_text());assert m['initial_parameter_sha256']=='113895a1679610c9df4787c22b1e513143c5ce28f66f44172106403884cda294'
    paths=tomli.loads((base/'carla-matched-evidence/run-v1/paths.toml').read_text());manifest=pathlib.Path(paths['new_manifest']);rows=list(csv.DictReader(manifest.open()));reference_path=old/'center-train-v3/catalog.json';reference=json.loads(reference_path.read_text())
    # Conservative entire route/tail coverage,not just nominal road IDs.
    original=json.loads((base/'carla-road-evidence/run-v1/train-catalog.json').read_text());directed_path=base/'carla-directed-evidence/run-v1/catalog.json';directed=json.loads(directed_path.read_text());bycase={c['id']:c for c in original['cases']+directed['cases']};seen={p['road'] for r in rows for p in bycase[r['case']]['points']}
    seen|={p['road'] for c in reference['cases'] for p in c['points']};assert seen=={3,13,15}
    invpath=base/'carla-road-evidence/Town01-tail-inventory.json';catalog=make_catalog(json.loads(invpath.read_text()),reference);evalroads={p['road'] for c in catalog['cases'] for p in c['points']};assert not seen&evalroads
    write_json(root/'catalog.json',catalog)
    coverage=dict(model_training_physical_roads=sorted(seen),current_evaluation_physical_roads=sorted(evalroads),all_ancestor_matched_rows=len(rows),all_driver_classes=sorted({r['driver'] for r in rows}),overlap=[],fresh_random_initialization=True,initialization_file=str(initial),matched_manifest=str(manifest),
        caveat='model training-unseen physical roads,not previously unseen by researchers;road14 was old development/validation;not pristine blind map selection;possible shared distant image background',
        future_split_if_failure=dict(TRAIN_candidates=[20,22],TRAIN_route_tails=[5,15],future_frozen_evaluation_candidates=[11,19],evaluation_route_tails=[0,8],exclude_current_eval_from_training=[7,8,12,14],old_12of12_test_never_training=True),training=0)
    write_json(root/'coverage.json',coverage);episodes=[]
    for c in catalog['cases']:
        for rep in range(2):episodes.append(dict(case=c['id'],side=c['side'],condition=c['condition'],mode='normal',seed=1102101+len(episodes),repeat=rep+1))
    random.Random(1102000).shuffle(episodes)
    prior=sum(p.stat().st_size for p in old.rglob('*') if p.is_file())+10*1024**2
    assert shutil.disk_usage(root).free>=42949672960 and sum(p.stat().st_size for p in REPO.rglob('*') if p.is_file())<10*1024**2
    protocol=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),purpose='frozen weight training-unseen-road evaluation,no training,test-led tuning or adaptive case additions',
        teacher_cases=[c['id'] for c in catalog['cases']],teacher_seeds=list(range(1101101,1101105)),teacher_resets=4,policy_episodes=episodes,policy_resets=8,max_main_steps=200,max_preparation_ticks=32,
        teacher_gate='all4ready/full footprint and strict goals,no collision/lane/timeout;otherwise no model run',policy_gate='all8strict goals;report straight/left/right and every failure,no tuning',
        same_weather='ReadyEnvironment fixedseed321012,formal Epic camera/physics unchanged',prior_accounted_bytes=prior,max_new_bytes=2147483648,min_free_bytes=16106127360,
        checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),client=str(client),julia='/home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia',training=0,old_test_used=False,published=False,uploaded=False)
    write_json(root/'protocol.json',protocol);(root/'protocol.sha256').write_text(digest(root/'protocol.json')+'\n')
    t=root/'teacher';t.mkdir();shutil.copy2(root/'catalog.json',t/'catalog.json')
    plan=dict(cases=protocol['teacher_cases'],seeds=protocol['teacher_seeds'],max_resets=4,max_main_steps=200,max_preparation_ticks=32,logical_split='diagnostic',client=str(client),container='juliafun-carla-unseen-teacher-20261023',prior_accounted_bytes=prior,max_new_bytes=2147483648,min_free_bytes=16106127360,training=0,heldout=0)
    snapshot(t,plan,[root/'protocol.json',root/'coverage.json',initial,matched,manifest,directed_path,invpath,reference_path,checkpoint,t/'catalog.json']);print(json.dumps(dict(frozen=True,training_seen=sorted(seen),evaluation=sorted(evalroads),teacher=4,policy_max=8,prior_accounted_bytes=prior)),flush=True)


def freeze_policy(root):
    p=json.loads((root/'protocol.json').read_text());assert digest(root/'protocol.json')==(root/'protocol.sha256').read_text().strip()
    if not json.loads((root/'teacher/analysis.json').read_text())['accepted']:raise ValueError('teacher quality gate failed;policy not released')
    stage=root/'policy'
    if stage.exists():raise ValueError('policy already frozen')
    certificate=root/'teacher/native-extra-certificate.json'
    if not certificate.exists():raise ValueError('additional native quality certificate required')
    stage.mkdir();catalog=json.loads((root/'catalog.json').read_text());catalog['study_max_resets']=8;write_json(stage/'catalog.json',catalog);episodes=p['policy_episodes'];inputs=[root/'protocol.json',root/'coverage.json',root/'teacher/analysis.json',certificate,stage/'catalog.json',pathlib.Path(p['checkpoint'])]
    paths=dict(catalog=str(stage/'catalog.json'),checkpoint=p['checkpoint'],case_ids=[e['case'] for e in episodes],seeds=[e['seed'] for e in episodes],sides=[e['side'] for e in episodes],conditions=[e['condition'] for e in episodes],modes=['normal']*8,sidecar_path=str(REPO/'e2e/carla/study_policy_sidecar.py'),input_paths=list(map(str,inputs)),input_sha256=[digest(f) for f in inputs]);(stage/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    plan=dict(episodes=episodes,evaluation=catalog['evaluation'],evaluation_kind='screen',max_resets=8,max_main_steps=200,max_preparation_ticks=32,max_source_observations=1600,max_online_model_forwards=1600,max_camera_captures=2080,
        client=p['client'],julia=p['julia'],container='juliafun-carla-unseen-policy-20261023',prior_accounted_bytes=p['prior_accounted_bytes'],heldout=1,training=0,
        limitations='untrained physical roads,already researched map;fixedweather no traffic;teacher preparation;two repeats per4conditions,not8independent scenes')
    snapshot(stage,plan,inputs+[stage/'paths.toml']);print('Frozen8actualpolicyepisodes,no teacher main,normal only,no training',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--action',required=True,choices=['freeze','teacher-run','policy-freeze','policy-run']);a.add_argument('--output',required=True);a.add_argument('--base');a.add_argument('--client');o=a.parse_args();root=pathlib.Path(o.output).resolve();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if o.action=='freeze':freeze(root,pathlib.Path(o.base).resolve(),pathlib.Path(o.client).resolve())
    elif o.action=='teacher-run':native_run(root/'teacher',collector='center_teacher_experiment.py',audit_fn=teacher_audit,budget_root=root.parent)
    elif o.action=='policy-freeze':freeze_policy(root)
    else:policy_run(root/'policy',policy=True,budget_root=root.parent)
