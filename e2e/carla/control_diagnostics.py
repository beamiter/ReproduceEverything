"""Audit dual-target native records. Simulator truth is used for diagnostics only."""
import csv,hashlib,json,math,pathlib,statistics,collections
from sidecar import clipped_control,bounded_control

def rows(path):
    with path.open() as stream:return list(csv.DictReader(stream))

def triple(row,prefix):return tuple(float(row[prefix+x]) for x in ('steer','throttle','brake'))

def audit_dataset(root):
    import numpy as np
    controls=rows(root/'control.csv');frames=rows(root/'frames.csv')
    if len(controls)!=len(frames) or not controls:raise ValueError('record count mismatch')
    by_episode=collections.defaultdict(list);previous={}
    for row,frame in zip(controls,frames):
        for key in ('file','source_frame','target_frame','episode'):
            if row[key]!=frame[key]:raise ValueError('dual-target link mismatch')
        if int(row['target_frame'])!=int(row['source_frame'])+1:raise ValueError('frame mismatch')
        raw=triple(row,'raw_');desired=triple(row,'desired_');recommendation=triple(row,'recommended_')
        prior=float(row['previous_actual']);requested=triple(row,'requested_');executed=triple(row,'executed_')
        for a,b in ((desired,clipped_control(raw)),(recommendation,bounded_control(raw,prior,.05)),(executed,bounded_control(requested,prior,.05))):
            if max(abs(x-y) for x,y in zip(a,b))>1e-5:raise ValueError('control contract mismatch')
        if row['driver']=='teacher' and max(abs(x-y) for x,y in zip(executed,recommendation))>1e-5:raise ValueError('teacher query/submission mismatch')
        if max(abs(float(frame[k])-recommendation[i]) for i,k in enumerate(('steer','throttle','brake')))>1e-5:raise ValueError('legacy target semantics mismatch')
        ep=int(row['episode'])
        if ep in previous and abs(prior-previous[ep])>1e-6:raise ValueError('actual previous ledger is stale')
        if ep not in previous and abs(prior)>1e-6:raise ValueError('episode controller state not reset')
        previous[ep]=executed[0];by_episode[ep].append(row)
        rawbytes=(root/row['file']).read_bytes()
        if len(rawbytes)!=64*40*3:raise ValueError('RGB size')
        pixels=np.asarray(np.frombuffer(rawbytes,dtype=np.uint8).reshape(40,64,3).transpose(1,0,2),dtype=np.float32)/np.float32(255)
        if hashlib.sha256(pixels.tobytes(order='F')).hexdigest()!=row['source_sha256']:raise ValueError('RGB tensor hash')
    return controls,by_episode

def analyze_diagnosis(root,cases):
    controls,episodes=audit_dataset(root);virtual=rows(root/'virtual-history.csv');index={(r['episode'],r['source_frame']):r for r in controls}
    groups=collections.defaultdict(list)
    for row in virtual:
        actual=index[(row['episode'],row['source_frame'])]
        if row['source_frame']!=row['query_frame'] or row['source_sha256']!=actual['source_sha256']:raise ValueError('virtual query changed observation/frame')
        for key,actual_key in [('previous_actual','previous_actual'),('ledger_steer','previous_actual'),('raw_steer','raw_steer'),('desired_steer','desired_steer')]:
            if abs(float(row[key])-float(actual[actual_key]))>1e-6:raise ValueError('virtual query changed real state or raw target')
        expected=bounded_control(triple(actual,'raw_'),float(row['previous_used']),.05)[0]
        if abs(expected-float(row['recommended_steer']))>1e-6:raise ValueError('virtual recommendation mismatch')
        groups[(row['episode'],row['source_frame'],row['case'])].append(row)
    spans=[];curve_cases=set()
    for (_,_,case),group in groups.items():
        if {float(x['previous_used']) for x in group}!={-.3,0.,.3}:raise ValueError('missing virtual histories')
        span=max(float(x['recommended_steer']) for x in group)-min(float(x['recommended_steer']) for x in group)
        spans.append(dict(case=case,span=span,driver=group[0]['driver']))
        if case.startswith(('left_','right_')) and span>=.1:curve_cases.add(case)
    summaries=[];curve_learner=[]
    for ep,values in sorted(episodes.items()):
        # Paired collection has teacher then learner for each predeclared case.
        case=cases[(ep-1)//2];diffs=[abs(float(x['desired_steer'])-float(x['recommended_steer'])) for x in values]
        summaries.append(dict(episode=ep,case=case,driver=values[0]['driver'],frames=len(values),
            mean_abs_target_difference=statistics.mean(diffs),fraction_difference_ge_05=statistics.mean(x>=.05 for x in diffs),
            opposite_sign_fraction=statistics.mean(float(x['desired_steer'])*float(x['recommended_steer'])<0 and min(abs(float(x['desired_steer'])),abs(float(x['recommended_steer'])))>=.02 for x in values),
            requested_vs_teacher_recommendation_mae=statistics.mean(abs(float(x['requested_steer'])-float(x['recommended_steer'])) for x in values),
            desired_independent_of_previous=True))
        if case.startswith(('left_','right_')) and values[0]['driver']=='learner':curve_learner.extend(diffs)
    fraction=statistics.mean(x>=.05 for x in curve_learner) if curve_learner else 0.
    return dict(episodes=len(episodes),frames_verified=len(controls),virtual_queries=len(virtual),virtual_state_groups=len(groups),
        counterfactual_curve_cases=sorted(curve_cases),curved_learner_frames=len(curve_learner),curved_learner_fraction_difference_ge_05=fraction,
        improvement_gate=len(curve_cases)>=2 and fraction>=.2,episode_summaries=summaries,virtual_spans=spans,
        caveat='Controller-memory counterfactual at one fixed native observation; not proof of two physically realized identical-image histories, nor proof this is the driving failure root cause.')
