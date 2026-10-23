"""Post-evaluation diagnosis only:reconstruct existing teacher,never feed truth to policy."""
import argparse,csv,json,math,pathlib
import numpy as np
from sensitivity_data import teacher_reference
from sidecar import clipped_control
from state_probe_experiment import digest,write_json

def audit(root):
    root=pathlib.Path(root);catalog=json.loads((root/'catalog.json').read_text());cases={c['id']:c for c in catalog['cases']};gain=catalog['teacher_gain'];report=json.loads((root/'policy/native-analysis.json').read_text());protocol=json.loads((root/'protocol.json').read_text());assert digest(protocol['checkpoint'])==protocol['checkpoint_sha256']
    # Fixed before calculations;no search across onset definitions or model changes.
    plan=dict(teacher_rows='all625recorded source labels',policy_rows='all725recorded source actions',obvious_error_threshold=.05,minimum_consecutive_frames=3,sign_target_threshold=.02,training=0,new_model_forwards=0,new_native_resets=0,
        semantics='privileged teacher reconstruction for diagnosis only;not executed controls,not optimality proof or uniquely causal attribution')
    destination=root/'failure-diagnostic'
    if destination.exists():raise ValueError('diagnosis already exists;no implicit repeat')
    destination.mkdir();write_json(destination/'protocol.json',plan);teacher_rows=list(csv.DictReader((root/'teacher/collection/control.csv').open()));teacher_results=json.loads((root/'teacher/results.json').read_text());teachers={r['episode']:r for r in teacher_results};cache={};delta=0.
    def native(stage,ep):
        key=(stage,ep)
        if key not in cache:
            d=root/stage/'collection/telemetry'/f'episode{ep}';cache[key]=(json.loads((d/'episode.json').read_text()),{x['frame']:x for x in map(json.loads,(d/'frames.jsonl').read_text().splitlines())},json.loads((d/'ready.json').read_text()))
        return cache[key]
    for r in teacher_rows:
        ep=int(r['episode']);info,fs,_=native('teacher',ep);raw=teacher_reference(fs[int(r['source_frame'])],info,cases[teachers[ep]['case']],gain);delta=max(delta,max(abs(a-float(r['raw_'+k])) for a,k in zip(raw,('steer','throttle','brake'))))
    assert len(teacher_rows)==625 and delta<1e-6
    rows=list(csv.DictReader((root/'policy/collection/trace.csv').open()));episodes=[];output=[];paired=[]
    for e in report['episodes']:
        ep=e['episode'];case=cases[e['case']];info,fs,ready=native('policy',ep);trace=[r for r in rows if int(r['episode'])==ep];streak=0;onset=None;errors=[];signs=0;first_goal_window=None
        teacher_ep=next(r['episode'] for r in teacher_results if r['case']==e['case']);_,_,tr=native('teacher',teacher_ep);d={k:abs(ready['final'][k]-tr['final'][k]) for k in ('speed','s','signed_cte','signed_heading','z','pitch','roll')};paired.append(dict(case=e['case'],seed=e['seed'],teacher_to_policy_initial_residual=d))
        for r in trace:
            source=fs[int(r['source_frame'])];raw=teacher_reference(source,info,case,gain);desired=clipped_control(raw)[0];prediction=float(r['raw_steer']);error=prediction-desired;errors.append(abs(error));wrong=abs(desired)>.02 and prediction*desired<0;signs+=wrong;streak=streak+1 if abs(error)>.05 else 0
            record=dict(episode=ep,case=e['case'],step=int(r['step']),source_frame=source['frame'],progress=source['route']['s'],cte=source['route']['signed_cte'],heading=source['route']['signed_heading'],teacher_desired_counterfactual=desired,policy_raw=prediction,policy_applied=float(r['applied_steer']),signed_error=error,raw_wrong_sign=wrong)
            output.append(record)
            if onset is None and streak==3:onset=dict(first_step=int(r['step'])-2,confirmed_at_step=int(r['step']),source_error_at_confirmation=record)
            v=source['route'];limits=catalog['evaluation']
            if first_goal_window is None and v['s']>=case['goal_s']-limits['goal_margin_m']:
                first_goal_window=dict(step=int(r['step']),progress=v['s'],goal_distance=v['goal_distance'],cte=v['signed_cte'],heading=v['signed_heading'],failed_geometry_checks=[k for k,bad in [('goal_distance',v['goal_distance']>limits['goal_radius_m']),('cte',abs(v['signed_cte'])>limits['goal_cte_m']),('heading',abs(v['signed_heading'])>math.radians(limits['goal_heading_deg'])),('recovery_hold',v['recovery_time']<0)] if bad])
        episodes.append(dict(episode=ep,case=e['case'],seed=e['seed'],steps=e['steps'],success=e['success'],terminal=e['terminal'],route_completion=e['route_completion'],first_persistent_desired_error=onset,teacher_counterfactual_steer_mae=float(np.mean(errors)),teacher_counterfactual_steer_max=max(errors),raw_wrong_sign_frames=signs,first_goal_progress_window=first_goal_window))
    with (destination/'frames.csv').open('w') as stream:w=csv.DictWriter(stream,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    value=dict(teacher_reconstruction_rows=len(teacher_rows),teacher_recorded_raw_max_delta=delta,policy_rows=len(rows),episodes=episodes,initial_residuals=paired,model_checkpoint_unchanged=digest(protocol['checkpoint'])==protocol['checkpoint_sha256'],new_model_forwards=0,training=0,new_native_resets=0,
        conclusion='frozen model fails untrained roads despite teacher feasibility;prediction deviations and state accumulation observed,appearance/curvature/background/state distribution still confounded;no unique cause or optimizer/capacity conclusion')
    write_json(destination/'analysis.json',value);print(json.dumps({k:value[k] for k in ('teacher_reconstruction_rows','teacher_recorded_raw_max_delta','policy_rows','new_model_forwards','model_checkpoint_unchanged')}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);audit(p.parse_args().root)
