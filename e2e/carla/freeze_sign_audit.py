"""Freeze already-used development steering cases and their full source episodes."""
import argparse,csv,json,pathlib,hashlib,shutil,subprocess
try:import tomllib as tomli
except ImportError:import tomli
from scale_data import digest

def freeze(stage,control,output):
    stage=pathlib.Path(stage).resolve();control=pathlib.Path(control).resolve();output=pathlib.Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('output must be empty; no implicit repeat')
    selected=list(csv.DictReader((stage/'run-v1/selection/development.csv').open()));selected=[r for r in selected if r['driver']=='learner'];assert len(selected)==48
    data=control/'run-v1/dagger-data';controls=list(csv.DictReader((data/'control.csv').open()));frames={r['file']:r for r in csv.DictReader((data/'frames.csv').open())};meta=tomli.loads((data/'dataset.toml').read_text());teacher_count=len(list(csv.DictReader((control/'run-v1/teacher-data/control.csv').open())))
    full=[]
    for i,c in enumerate(controls):
        ep=int(c['episode'])
        if ep not in (9,10):continue
        case=meta['scenario_ids'][ep-1];full.append(dict(index=teacher_count+i+1,side='right' if ep==9 else 'left',driver='learner',episode='learner:'+str(ep),case=case,role='development',file=str(data/c['file']),tensor_sha256=c['source_sha256'],speed=frames[c['file']]['speed'],desired_steer=c['desired_steer'],desired_drive=float(c['desired_throttle'])-float(c['desired_brake']),progress=c['route_s'],cte=c['cte'],heading=c['heading'],source_frame=c['source_frame'],target_frame=c['target_frame'],previous_actual=c['previous_actual']))
    assert len(full)==106 and set(int(x['index']) for x in selected)<=set(x['index'] for x in full)
    output.mkdir(parents=True)
    for name,rows in [('selected48.csv',selected),('full106.csv',full)]:
        with (output/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    repo=pathlib.Path(__file__).resolve().parents[2];models={a:stage/'run-v1/fits'/a/'diagnostic-policy.jls' for a in ('old_two','new_twelve')}
    inputs={str(p):digest(p) for p in [data/'frames.csv',data/'control.csv',data/'dataset.toml',control/'run-v1/teacher-data/control.csv',stage/'run-v1/contract.json',stage/'run-v1/selection/selection.json',stage/'run-v1/selection/development.csv',*models.values()]}
    for arm in models:
        for p in [stage/'run-v1/selection'/(arm+'.csv'),stage/'run-v1/fits'/arm/'final-development.csv']:inputs[str(p)]=digest(p)
        for row in csv.DictReader((stage/'run-v1/selection'/(arm+'.csv')).open()):inputs[row['file']]=digest(row['file'])
    for row in full:inputs[row['file']]=digest(row['file'])
    sources=[repo/'e2e/run_carla_sign_audit.jl',repo/'e2e/carla/sign_audit.py',repo/'e2e/carla/freeze_sign_audit.py',repo/'e2e/run_carla_scale.jl',repo/'e2e/carla_route.jl',repo/'e2e/carla_control_contract.jl',repo/'e2e/carla/recovery_sidecar.py',repo/'e2e/carla/route_scenarios.py',repo/'docs/CARLA_SIGN_AUDIT.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),case_classification='previously used development48 plus full same2 episodes106; not independent tests or TRAIN',selected_cases=48,full_frames=106,model_paths={k:str(v) for k,v in models.items()},wrong_definition='abs(teacher desired)>.02 and candidate_raw*teacher<0; denominator24/side, no prediction magnitude threshold',target_thresholds=[0,.02,.05,.1],prediction_margins=[0,.02,.05,.1],persistence='consecutive source frames of full same episode,not sparse selected order; no independent event count',counterfactual_speeds=['actual',0,1.5,3],counterfactual_commands=[1,2,3],counterfactual_caveat='commands1/3 absent from training; speed0 outside moving TRAIN support; sensitivity not causality or driving',nearest='same-side unique TRAIN pixel RMS and per-model encoder squaredL2,overall and learner-only; no identity/independence claim',geometry='2D reconstruction from recorded route_s/cte/heading plus frozen route points; compare pursuit sign and implied wheel scale,not measured full3D or physical intervention',candidate_applied='hypothetical clipped/rate-limited using original driver previous steering; never actually submitted',actual_response='only original dataset driver actions and following source row; final next state missing; no raw timestamps in old dataset',inputs=inputs,manifests={n:digest(output/n) for n in ('selected48.csv','full106.csv')},sources={str(p.relative_to(repo)):digest(p) for p in sources},fits=0,carla=0,heldout=0,publish=False,upload=False)
    (output/'contract.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n');(output/'contract.sha256').write_text(digest(output/'contract.json')+'\n')
    for p in sources:
        dest=output/'source'/p.relative_to(repo);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    return plan
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('stage','control','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();x=freeze(a.stage,a.control,a.output);print(json.dumps({'selected':x['selected_cases'],'full':x['full_frames'],'fits':0,'carla':0}))
