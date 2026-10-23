#!/usr/bin/env python3
"""Freeze identical unique-image pools and explicit recovery sampling weights."""
import argparse,csv,json,pathlib,subprocess
from scale_data import read_rows,digest

def thin_episode(rows,count,min_gap=3):
    rows=sorted(rows,key=lambda r:r['index'])
    if len(rows)<count:raise ValueError('not enough unique frames before training')
    chosen=[rows[round(i*(len(rows)-1)/(count-1))] for i in range(count)]
    frames=[int(r['source_frame']) for r in chosen]
    if any(b-a<min_gap for a,b in zip(frames,frames[1:])):raise ValueError('requested temporal thinning unavailable')
    return chosen

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('teacher-data','dagger-data','scale-manifest','initial','output'):p.add_argument('--'+n,required=True)
    a=p.parse_args();root=pathlib.Path(a.output).resolve()
    if root.exists() and any(root.iterdir()):p.error('output must be empty')
    rows,inputs=read_rows(a.teacher_data,a.dagger_data);records={};offset=0
    for path in map(pathlib.Path,[a.teacher_data,a.dagger_data]):
        controls=list(csv.DictReader((path/'control.csv').open()))
        for i,row in enumerate(controls):records[offset+i+1]=row
        offset+=len(controls)
    for row in rows:row['source_frame']=int(records[row['index']]['source_frame'])
    pool=[];availability={}
    for side in ('left','right'):
        group=[r for r in rows if r['role']=='train' and r['side']==side]
        learner=[r for r in group if r['driver']=='learner'];teacher=[r for r in group if r['driver']=='teacher']
        availability[side]=dict(learner_moving_unique_images=len({r['tensor_sha256'] for r in learner}),learner_rollouts=len({r['episode'] for r in learner}),teacher_rollouts=len({r['episode'] for r in teacher}))
        for ep in sorted({r['episode'] for r in teacher}):pool.extend(thin_episode([r for r in teacher if r['episode']==ep],28))
        pool.extend(thin_episode(learner,8))
    if len(pool)!=128 or len({r['tensor_sha256'] for r in pool})!=128:raise ValueError('unique common pool invalid')
    devfile=pathlib.Path(a.scale_manifest).resolve()/'development.csv';dev=list(csv.DictReader(devfile.open()))
    if len(dev)!=96 or {r['episode'] for r in pool}&{r['episode'] for r in dev}:raise ValueError('development episode leakage')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'pool.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(pool[0]));w.writeheader();w.writerows(pool)
    (root/'development.csv').write_bytes(devfile.read_bytes())
    for row in pool+dev:inputs[row['file']]=digest(row['file'])
    inputs[str(devfile)]=digest(devfile);initial=pathlib.Path(a.initial).resolve();inputs[str(initial)]=digest(initial)
    repo=pathlib.Path(__file__).resolve().parents[2]
    sources=[repo/'e2e/visual_policy.jl',repo/'e2e/run_carla_ratio.jl',repo/'e2e/run_carla_scale.jl',repo/'e2e/carla/freeze_ratio.py',repo/'e2e/carla/scale_data.py',repo/'docs/CARLA_RECOVERY_RATIO_STAGE.md']
    plan=dict(base_local_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),published_sha='57a4c0bbcc022b2df9759ab8a77f1157ccbc4ec3',unique_images=128,per_side=dict(teacher=56,learner=8),availability=availability,
        source_classification='old TRAIN pool and unchanged old development96; correlated frames,not independent recovery events',minimum_source_frame_gap=3,initial=str(initial),initial_parameters='113895a1679610c9df4787c22b1e513143c5ce28f66f44172106403884cda294',
        arms=dict(control=dict(teacher_draws_per_side=56,learner_draws_per_side=8),recovery3x=dict(teacher_draws_per_side=40,learner_draws_per_side=24)),epochs=400,updates_per_arm=800,seconds_per_arm=180,draws_per_epoch=128,expected_exposures_per_arm=51200,batchsize=64,seed=77002,lr=.0003,augmentation=False,
        stopping='fixed final800,or nonfinite/time180; no best-checkpoint or development stop',relative_benefit='both development learner steering MAE <=.90control; each side overall MAE <=1.05control and wrong signs not increased; equal budget and initial weights',strict_per_side='same scale diagnostic thresholds',
        inputs=inputs,pool_sha256=digest(root/'pool.csv'),development_sha256=digest(root/'development.csv'),sources={str(s.relative_to(repo)):digest(s) for s in sources},carla=0,heldout=0,publish=False,upload=False)
    (root/'contract.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n');(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n');print(json.dumps(availability,indent=2))
if __name__=='__main__':main()
