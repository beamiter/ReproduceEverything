#!/usr/bin/env python3
"""Bounded24-reset real policy control pilot, heldout/training prohibited."""
import argparse,copy,json,pathlib,random,shutil,subprocess,signal
from state_probe_experiment import REPO,IMAGE,digest,write_json,run


def freeze(root,calibration,road,checkpoint,client,julia):
    if not json.loads((calibration/'native-audit.json').read_text())['acceptance']:raise ValueError('preparation calibration required')
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('empty new output required')
    source=road/'train-catalog.json';catalog=json.loads(source.read_text());cases=[]
    for side in ('left','right'):
        base=next(c for c in catalog['cases'] if c['road_kind']==side and c['id'].endswith('_center'))
        for condition,(s,offset,yaw) in zip('ab',[(5.7,.68,-4.),(6.7,.72,-2.5)]):
            cases.append(dict(copy.deepcopy(base),id='policy_'+side+'_'+condition,initial_offset_m=0.,initial_yaw_deg=0.,
                target_offset_m=offset,target_yaw_deg=yaw,probe_spawn_s=s,probe_stage='late',probe_heading='negative',side=side,condition=condition))
    catalog['cases']=cases;write_json(root/'catalog.json',catalog)
    modes=['normal','black','frozen','shuffle','speed_only','fixed'];episodes=[dict(case=c['id'],side=c['side'],condition=c['condition'],mode=m,seed=956101+i) for i,c in enumerate(cases) for m in modes];random.Random(956000).shuffle(episodes)
    inputs=[source,root/'catalog.json',checkpoint,calibration/'contract.json',calibration/'native-audit.json']
    paths=dict(catalog=str(root/'catalog.json'),checkpoint=str(checkpoint),case_ids=[e['case'] for e in episodes],seeds=[e['seed'] for e in episodes],modes=[e['mode'] for e in episodes],sides=[e['side'] for e in episodes],conditions=[e['condition'] for e in episodes],input_paths=list(map(str,inputs)),input_sha256=[digest(p) for p in inputs])
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_READY_POLICY.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),version='ready_policy_pilot_v1',
        hypothesis='measured-ready initialization may expose actual frozen policy tracking ability;do not infer it from teacher/shadow success',
        logical_split='new initial conditions on used TRAIN roads;hypothesis-driven development,not heldout or unseen-road test',
        episodes=episodes,case_ids=paths['case_ids'],seeds=paths['seeds'],modes=paths['modes'],camera='formalbaseline64x40 fov90 x1.5/z1.6',
        preparation='passed v2 recipe,<=32ticks,rollin deadline28,oneexplicit reanchor,3free measured gate;teacher only inpreparation;not autonomous startup',
        main='inference-only,teacher queries/implicitSTEP/trainingROLL prohibited;RGB->Julia frozenCNN->bounded actualVehicleControl->newRGB;truth only setup/evaluator',
        navigation='originalTRAIN command2 retained for both route directions;no claim of navigation branch selection',
        checkpoint=str(checkpoint),model_selection='already frozen new_six diagnostic candidate;successful single-road9/9 checkpoint never touched',
        acceptance='all4normal goalsuccess,no collision/lane/heading/corridor failure;bothsides normal meancompletion >=max(speed_only,fixed)+.20;eachvisualablation successes<=2/4. Otherwise fail;no online tuning/replacement/extraresets',
        evaluation=catalog['evaluation'],max_resets=24,max_preparation_ticks=32,max_main_steps=200,max_source_observations=4800,
        max_online_model_forwards=3200,max_camera_captures=6240,offline_replay='one all-actual-input batch<=2e-6;hash rawRGB,inputFloat32,speed/nav;not live image replay',
        max_new_bytes=2147483648,min_free_bytes=16106127360,min_start_free_bytes=42949672960,max_native_wall_seconds=1800,
        client=str(client),julia=julia,container='juliafun-carla-ready-policy-v1-20261022',ports=[25200,25201],image=IMAGE,quality='Epic',map='Town01',
        training=0,heldout=0,published=False,uploaded=False,inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print('Frozen24actualpolicy/baseline resets;<=32prep+200main each;no teacher inmain,no training/heldout',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['freeze','run']);p.add_argument('--output',required=True)
    for k in ('calibration','road','checkpoint','client','julia'):p.add_argument('--'+k)
    a=p.parse_args();root=pathlib.Path(a.output).resolve()
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if a.action=='freeze':
        if not all(getattr(a,k) for k in ('calibration','road','checkpoint','client','julia')):p.error('source paths required')
        freeze(root,*[pathlib.Path(getattr(a,k)).resolve() for k in ('calibration','road','checkpoint','client')],a.julia)
    else:run(root,policy=True)
