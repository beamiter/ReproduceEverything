#!/usr/bin/env python3
"""Freeze eight old TRAIN frames for optimization diagnostics, not generalization."""
import argparse,csv,hashlib,json,pathlib,subprocess
try:import tomllib as tomli
except ImportError:import tomli

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('teacher-data','dagger-data','checkpoint','output'):p.add_argument('--'+n,required=True)
    a=p.parse_args();root=pathlib.Path(a.output).resolve()
    if root.exists() and any(root.iterdir()):p.error('output must be empty')
    datasets=[pathlib.Path(a.teacher_data).resolve(),pathlib.Path(a.dagger_data).resolve()];selected=[];inputs={};offset=0
    for driver,path in zip(['teacher','learner'],datasets):
        meta=tomli.loads((path/'dataset.toml').read_text())
        if meta.get('split')!='train' or meta.get('control_contract')!='dual-target-v1':raise ValueError('only audited TRAIN metadata accepted')
        rows=list(csv.DictReader((path/'control.csv').open()));assert len(rows)==meta['samples']
        for name in ('dataset.toml','frames.csv','control.csv'):inputs[str(path/name)]=digest(path/name)
        for side,case in [('left','left_thirteen_reverse_'+('center' if driver=='teacher' else 'left')),('right','right_thirteen_forward_'+('center' if driver=='teacher' else 'right'))]:
            ep=meta['scenario_ids'].index(case)+1;candidates=[(i,row) for i,row in enumerate(rows) if int(row['episode'])==ep];maximum=max(float(x['route_s']) for _,x in candidates)
            for fraction in (.2,.75):
                index,row=min(candidates,key=lambda item:abs(float(item[1]['route_s'])-fraction*maximum));image=path/row['file'];inputs[str(image)]=digest(image)
                selected.append(dict(side=side,driver=driver,fraction=fraction,index=offset+index+1,case=case,episode=ep,file=str(image),file_sha256=digest(image),tensor_sha256=row['source_sha256'],speed=float(next(x for x in csv.DictReader((path/'frames.csv').open()) if x['file']==row['file'])['speed']),
                    desired_steer=float(row['desired_steer']),desired_drive=float(row['desired_throttle'])-float(row['desired_brake']),recommended_steer=float(row['recommended_steer']),source_frame=int(row['source_frame']),target_frame=int(row['target_frame']),route_s=float(row['route_s']),cte=float(row['cte']),heading=float(row['heading'])))
        offset+=len(rows)
    assert offset==7482 and len(selected)==8 and len({s['index'] for s in selected})==8
    selected.sort(key=lambda x:(x['side'],x['driver']!='teacher',x['fraction']))
    checkpoint=pathlib.Path(a.checkpoint).resolve();assert digest(checkpoint)=='a85c01bb946b36534ab976aa99337840e41a2612d45e920485bba313eb8dfe94';inputs[str(checkpoint)]=digest(checkpoint)
    repo=pathlib.Path(__file__).resolve().parents[2];root.mkdir(parents=True,exist_ok=True)
    with (root/'selection.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
    sources=[repo/'e2e/run_carla_minimal_fit.jl',repo/'e2e/carla/freeze_minimal_fit.py',repo/'e2e/visual_policy.jl',repo/'e2e/carla_control_contract.jl',repo/'docs/CARLA_MINIMAL_FIT_STAGE.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),source_classification='old audited train only; never sensitivity/camera/heldout frames',unique_frames=8,source_train_frames=7482,selection=selected,selection_sha256=digest(root/'selection.csv'),datasets=list(map(str,datasets)),checkpoint=str(checkpoint),inputs=inputs,
        fit_levels=['single_left','single_right','left4','right4','both8'],seedbase=66000,max_updates_per_fit=800,max_seconds_per_fit=120,max_fit_updates=4000,max_fit_seconds=600,path_audit_updates=6,lr=.0003,optimizer='original Flux.Adam',loss='original .5*steerMSE+.02*driveMSE',augmentations=False,
        success=dict(loss=1e-4,steer_mae=.005,steer_max=.02,drive_mae=.02,drive_max=.05,wrong_steer_sign=0),stop='first joint success,800 updates,120sec or nonfinite; no extra fits or hyperparameter search',
        numerical_fixture=dict(seed=66000,batch=2,dtype='Float64',coordinates=4,epsilon=1e-6,absolute_tolerance=1e-7,relative_tolerance=.005),native_runs=0,heldout=0,upload=False,publish=False,sources={str(q.relative_to(repo)):digest(q) for q in sources})
    (root/'contract.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n');(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n');print('Frozen8 old TRAIN frames; five finite memorization diagnostics,not driving/generalization')
if __name__=='__main__':main()
