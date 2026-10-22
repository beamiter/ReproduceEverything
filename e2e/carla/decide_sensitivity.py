#!/usr/bin/env python3
"""Exploratory interval bounds/actuator accounting, no new model calls or fits.

The observed-three-image convex hull is a descriptive oracle bound, not an
implementable policy or a bound for unobserved images or temporal filters.
"""
import argparse,csv,json,pathlib,itertools
import numpy as np
from sidecar import bounded_control
from analyze_sensitivity import distribution

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=pathlib.Path(a.run);output=pathlib.Path(a.output)
    if output.exists():p.error('output already exists')
    read=lambda p:list(csv.DictReader(p.open()))
    samples=read(root/'samples.csv');pred={r['id']:r for r in read(root/'predictions/predictions.csv')};rows={}
    for r in samples:
        f=pathlib.Path(r['image']).parent/'policy.csv'
        if f not in rows:rows[f]=read(f)
    summaries={}
    for case in ('left_center','right_center'):
        groups=[[r for r in samples if r['profile']=='baseline' and r['case']==case and int(r['step'])==s] for s in range(1,41)]
        groups=[g for g in groups if float(g[0]['speed'])>.5]
        raw_desired=[];raw_recommended=[];bounded_error=[];bounded_ranges=[];raw_bias_outside=rec_bias_outside=applied_bias_outside=0;limited=0
        for group in groups:
            raw=np.array([float(pred[r['id']]['raw_steer']) for r in group]);bounded=[]
            for r in group:
                at=int(r['step'])-1;previous=0. if at==0 else float(rows[pathlib.Path(r['image']).parent/'policy.csv'][at-1]['executed_steer'])
                prediction=pred[r['id']];u=tuple(float(prediction[k]) for k in ('steer','throttle','brake'))
                submitted=bounded_control(u,previous,.05)[0];bounded.append(submitted);limited+=int(abs(submitted-u[0])>1e-6)
            bounded=np.array(bounded);desired=float(group[0]['teacher_desired']);recommended=float(group[0]['teacher_recommended'])
            raw_desired.append(max(raw.min()-desired,desired-raw.max(),0.));raw_recommended.append(max(raw.min()-recommended,recommended-raw.max(),0.))
            raw_bias_outside+=int(not raw.min()<=desired<=raw.max());rec_bias_outside+=int(not raw.min()<=recommended<=raw.max());applied_bias_outside+=int(not bounded.min()<=recommended<=bounded.max())
            bounded_error.extend(abs(bounded-recommended));bounded_ranges.append(np.ptp(bounded))
        summaries[case]=dict(moving_states=len(groups),moving_predictions=len(groups)*3,desired_outside_observed_raw_hull=raw_bias_outside,recommended_outside_observed_raw_hull=rec_bias_outside,recommended_outside_conditional_bounded_hull=applied_bias_outside,
            oracle_nearest_observed_raw_to_desired=distribution(raw_desired),oracle_nearest_observed_raw_to_recommended=distribution(raw_recommended),conditional_bounded_error_to_recommended=distribution(bounded_error),conditional_bounded_repeat_range=distribution(bounded_ranges),conditional_steer_slew_limited=limited)
    decision=dict(analysis_scope='supplementary exploratory accounting,after preregistered fixed-input diagnostics; no changed primary metric or extra model calls',baseline=summaries,candidate_selected=False,training_fits=0,native_evaluations=0,heldout=0,
        reason='observed visual variation is not the whole teacher-relative bias; row replacements improve/hurt about equally,upper black occlusion improves left but substantially worsens right; prior fixed spatial gate already failed. No directionally consistent single-variable learning candidate justified by these two used-state prefixes.',
        caveats=['teacher is a controller reference,not unique optimal action','desired and rate-limited recommended differ; report both','conditional actuator output holds actual recorded previous control fixed and does not advance state','oracle interval uses truth only as descriptive bound,not policy input or deployable selection','does not exclude representation/data/teacher mismatch or future robustness work; no closed-loop improvement demonstrated'])
    output.write_text(json.dumps(decision,indent=2)+'\n');print(json.dumps(decision,indent=2))
if __name__=='__main__':main()
