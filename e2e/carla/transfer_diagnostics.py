"""Analyze matched development observations; never fit or read held-out datasets."""
import argparse,csv,hashlib,json,math,pathlib,statistics

def state_match(a,b):
    limits={'route_s':.005,'cte':.005,'heading':math.radians(.05),'speed':.01,'teacher_steer':.002}
    return all(abs(float(a[k])-float(b[k]))<=v for k,v in limits.items())

def appearance_gate(values,case_count):
    return bool(values) and case_count>=2 and statistics.mean(values)>=.03 and sum(v>=.05 for v in values)/len(values)>=.3

def read_rows(directory):
    with (directory/'observations.csv').open() as f:return list(csv.DictReader(f))

def mean(values):return statistics.mean(values) if values else None

def analyze(root):
    import numpy as np
    rows={p.name:read_rows(p) for p in root.iterdir() if p.is_dir() and (p/'observations.csv').exists()}
    if len(rows)!=12:raise ValueError('expected exactly twelve diagnostic episodes')
    frames=0
    for name,values in rows.items():
        for row in values:
            if int(row['target_frame'])!=int(row['source_frame'])+1:raise ValueError('frame alignment')
            raw=(root/name/row['file']).read_bytes()
            if len(raw)!=64*40*3:raise ValueError('RGB payload')
            image=np.asarray(np.frombuffer(raw,dtype=np.uint8).reshape(40,64,3).transpose(1,0,2),dtype=np.float32)/np.float32(255)
            if hashlib.sha256(image.tobytes(order='F')).hexdigest()!=row['source_sha256']:raise ValueError('model input hash mismatch')
            frames+=1
    pairs=[];deltas=[];matched_cases=0
    for name,a in rows.items():
        if not name.startswith('teacher-w1-'):continue
        case=name[len('teacher-w1-'):];b=rows['teacher-w2-'+case]
        matched=[(x,y) for x,y in zip(a,b) if state_match(x,y)]
        if matched:matched_cases+=1
        changes=[abs(float(x['road1_steer'])-float(y['road1_steer'])) for x,y in matched];deltas.extend(changes)
        pairs.append(dict(case=case,weather1_frames=len(a),weather2_frames=len(b),paired_steps=min(len(a),len(b)),matched=len(matched),
            unmatched=min(len(a),len(b))-len(matched),unpaired=abs(len(a)-len(b)),
            mean_abs_steer_change=mean(changes),fraction_change_ge_05=mean([x>=.05 for x in changes]),
            changed_images=sum(x['source_sha256']!=y['source_sha256'] for x,y in matched),
            model_changes={key:mean([abs(float(x[key])-float(y[key])) for x,y in matched]) for key in ('baseline_steer','road1_steer','road2_steer')}))
    distribution=[]
    for name,a in rows.items():
        if not name.startswith('teacher-w1-'):continue
        case=name[len('teacher-w1-'):];b=rows['learner-w1-'+case]
        bins_a={int(float(x['route_s'])//2) for x in a};bins_b={int(float(x['route_s'])//2) for x in b};common=bins_a&bins_b
        def stats(values):
            selected=[x for x in values if int(float(x['route_s'])//2) in common]
            return dict(total_frames=len(values),common_frames=len(selected),
                steer_mae=mean([abs(float(x['road1_steer'])-float(x['teacher_steer'])) for x in selected]),
                mean_abs_cte=mean([abs(float(x['cte'])) for x in selected]),
                mean_abs_heading_deg=mean([abs(math.degrees(float(x['heading']))) for x in selected]),
                teacher_at_rate_limit=mean([abs(float(x['teacher_steer'])-float(x['previous_steer']))>=.07499 for x in selected]))
        distribution.append(dict(case=case,common_progress_bins=sorted(common),teacher=stats(a),learner=stats(b)))
    return dict(purpose='development diagnosis, not held-out evaluation',frames_verified=frames,episodes=len(rows),
        appearance=dict(pairs=pairs,matched_frames=len(deltas),matched_cases=matched_cases,
            mean_abs_steer_change=mean(deltas),fraction_change_ge_05=mean([x>=.05 for x in deltas]),
            gate_passed=appearance_gate(deltas,matched_cases)),distribution=distribution,
        limitations=['Weather pairs control geometry only where state-match tolerances pass.',
            'Teacher/learner common progress bins are not identical states; errors also depend on previous actuator history.',
            'Curvature versus road appearance remains observational, not fully causally isolated.'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=analyze(pathlib.Path(a.data));pathlib.Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
