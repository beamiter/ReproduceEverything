"""Prespecified matched-source diagnostics; existing development is not a test."""
import collections,csv,math,pathlib

def metrics(rows):
    if not rows:return dict(samples=0)
    target=[float(r['steer_target']) for r in rows];pred=[float(r['steer_pred']) for r in rows]
    error=[abs(a-b) for a,b in zip(target,pred)];drive=[abs(float(r['drive_target'])-float(r['drive_pred'])) for r in rows]
    assert all(math.isfinite(x) for x in target+pred+error+drive)
    return dict(samples=len(rows),episodes=sorted({r['episode'] for r in rows}),steer_mae=sum(error)/len(rows),steer_max=max(error),drive_mae=sum(drive)/len(rows),drive_max=max(drive),wrong_sign=sum(abs(a)>.02 and a*b<0 for a,b in zip(target,pred)),obvious_wrong_sign=sum(abs(a)>.02 and abs(b)>.05 and a*b<0 for a,b in zip(target,pred)),negative_targets=sum(a<-.02 for a in target),near_zero_targets=sum(abs(a)<=.02 for a in target))

def parts(rows):
    result={'overall':metrics(rows)}
    for side in ('left','right'):
        selected=[r for r in rows if r['side']==side];result[side]=metrics(selected)
        for driver in ('teacher','learner'):
            group=[r for r in selected if r['driver']==driver];name=side+'_'+driver
            result[name]=metrics(group)
            for sign in ('negative','near_zero','positive'):
                subset=[r for r in group if ('negative' if float(r['steer_target'])<-.02 else 'positive' if float(r['steer_target'])>.02 else 'near_zero')==sign]
                result[name+'_'+sign]=metrics(subset)
        for high in (True,False):
            subset=[r for r in selected if (abs(float(r['cte']))>=.3 or abs(float(r['heading']))>=math.radians(8))==high]
            result[side+('_high_error' if high else '_low_error')]=metrics(subset)
    return result

def read_predictions(path):
    with pathlib.Path(path).open() as stream:return list(csv.DictReader(stream))

def benefit_gate(results,scores,paired):
    reasons=[]
    if len(results)!=2:return dict(passed=False,reasons=['incomplete arms'])
    a,b=results
    if not paired:reasons.append('sampling/exposure not exactly paired')
    if any(r['updates']!=800 or r['images_exposed']!=51200 or r['batchsize']!=64 for r in results):reasons.append('unequal or incomplete fixed budget')
    if a['initial_parameter_sha256']!=b['initial_parameter_sha256']:reasons.append('different initialization')
    if not b['final_train']['strict_per_side_pass'] or not b['final_development']['strict_per_side_pass']:reasons.append('candidate absolute TRAIN/DEV per-side accuracy gate failed')
    old=scores['old_two']['development'];new=scores['new_six']['development']
    primary='right_learner_negative'
    if old[primary]['samples']<8 or new[primary]['samples']!=old[primary]['samples']:reasons.append('insufficient unchanged right negative diagnostics')
    elif new[primary]['steer_mae']>.9*old[primary]['steer_mae'] or new[primary]['steer_max']>old[primary]['steer_max']:reasons.append('right negative recovery benefit below10% or maximum worsened')
    for group in ['left','right','left_teacher','right_teacher','left_learner','right_learner']:
        x,y=old[group],new[group]
        if y['steer_mae']>1.05*x['steer_mae'] or y['steer_max']>max(.02,1.05*x['steer_max']):reasons.append(group+' error regression')
        if y['wrong_sign']>x['wrong_sign'] or y['obvious_wrong_sign']>x['obvious_wrong_sign']:reasons.append(group+' sign regression')
    return dict(passed=not reasons,reasons=reasons)
