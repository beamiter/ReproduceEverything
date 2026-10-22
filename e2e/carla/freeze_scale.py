#!/usr/bin/env python3
"""Freeze nested TRAIN/development sets before any fitting, never held-out tests."""
import argparse,csv,json,pathlib,subprocess
from scale_data import read_rows,nested_side_order,development_rows,digest,LEVELS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('teacher-data','dagger-data','anchors','initial','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();root=pathlib.Path(a.output).resolve()
    if root.exists() and any(root.iterdir()):p.error('output must be empty')
    rows,inputs=read_rows(a.teacher_data,a.dagger_data);anchors=list(csv.DictReader(pathlib.Path(a.anchors).open()))
    orders={side:nested_side_order([r for r in rows if r['role']=='train' and r['side']==side],[int(r['index']) for r in anchors if r['side']==side]) for side in ('left','right')}
    dev=development_rows(rows);maxtrain=orders['left']+orders['right']
    if {r['episode'] for r in maxtrain}&{r['episode'] for r in dev}:raise ValueError('episode leakage')
    selected={r['index']:r for r in maxtrain+dev};root.mkdir(parents=True,exist_ok=True)
    def write(name,rs):
        with (root/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    subsets={}
    for n in LEVELS:
        subset=orders['left'][:n//2]+orders['right'][:n//2];write(f'train{n}.csv',subset)
        subsets[str(n)]=dict(frames=len(subset),left=n//2,right=n//2,teacher=sum(r['driver']=='teacher' for r in subset),learner=sum(r['driver']=='learner' for r in subset),episodes=sorted({r['episode'] for r in subset}))
    write('development.csv',dev)
    for r in selected.values():inputs[r['file']]=digest(r['file'])
    for name in (a.anchors,a.initial):inputs[str(pathlib.Path(name).resolve())]=digest(name)
    repo=pathlib.Path(__file__).resolve().parents[2]
    sources=[repo/'e2e/run_carla_scale.jl',repo/'e2e/carla/scale_data.py',repo/'e2e/carla/freeze_scale.py',repo/'e2e/visual_policy.jl',repo/'e2e/carla_control_contract.jl',repo/'docs/CARLA_SAMPLE_SCALE_STAGE.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),levels=list(LEVELS),subsets=subsets,development_frames=96,development_episode_keys=sorted({r['episode'] for r in dev}),
        source_classification='old TRAIN corpus re-split by episode; previously used in research,not new independent test',initialization='new original architecture seed77001,shared snapshot; no a85 pretrained weights',initial=str(pathlib.Path(a.initial).resolve()),
        max_updates_per_level=800,max_seconds_per_level=180,max_updates=3200,max_seconds=720,seed=77002,batchsize=64,lr=.0003,augmentation=False,checkpoint_selection='first TRAIN strict per-side threshold at audit interval20; never development',
        strict_per_side=dict(loss=1e-4,steer_mae=.005,steer_max=.02,drive_mae=.02,drive_max=.05,wrong_sign=0),recovery_proxy='abs(cte)>=.3m OR abs(heading)>=8deg; score only',
        development_use='initial/final only; no updates/stopping/selection',sample_exposure='actual batch index ledger,per-sample counts; unequal acrossN,not isolated causal N experiment',inputs=inputs,
        manifests={f.name:digest(f) for f in root.glob('*.csv')},sources={str(q.relative_to(repo)):digest(q) for q in sources},carla=0,heldout=0,upload=False,publish=False)
    (root/'contract.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n');(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n');print(json.dumps(subsets,indent=2))
if __name__=='__main__':main()
