"""Full-query and source-window comparison; descriptive only, never reselect or regrade."""
import argparse,csv,json,pathlib
import numpy as np
from identifiability_audit import write


def describe(root,previous):
    root=pathlib.Path(root);previous=pathlib.Path(previous);out=root/'all-query-description.json'
    if out.exists():raise ValueError('new output required')
    rows=json.loads((root/'records.json').read_text());by={r['id']:r for r in rows};refs={r['id']:r for r in rows if r['role']=='reference'};analysis=json.loads((root/'analysis.json').read_text());prev_rows={r['id']:r for r in json.loads((previous/'records.json').read_text())};prev=json.loads((previous/'analysis.json').read_text());old_queries={prev_rows[m['query_id']]['input_sha256']:m for m in prev['matches']};paths=json.loads((root/'paths.json').read_text());pred=np.fromfile(pathlib.Path(paths['query_cache'])/'fresh-predictions.f32',np.float32).reshape(2,paths['query_size'],order='F');refpred=np.fromfile(pathlib.Path(paths['reference_cache'])/'fresh-predictions.f32',np.float32).reshape(2,paths['reference_size'],order='F');newrun=pathlib.Path(paths['query_cache']).parent;ledger=list(csv.DictReader((newrun/'collection/ledger.csv').open()));base=newrun.parents[1];manifest=list(csv.DictReader((base/'carla-multiroad-evidence/study-v3/learning/fresh.csv').open()));cases=[];source_only=[];comparisons=dict(both=0,actual_only=0,source_only=0,neither=0)
    for m in analysis['matches']:
        q=by[m['query_id']];old=old_queries[q['input_sha256']];key='both' if m['matched'] and old['matched'] else 'actual_only' if m['matched'] else 'source_only' if old['matched'] else 'neither';comparisons[key]+=1;lr=ledger[q['cache_index']];assert lr['source_frame']==str(q['frame']) and int(lr['episode'])==q['episode'];drive=float(lr['desired_throttle'])-float(lr['desired_brake']);p=pred[:,q['cache_index']];case=dict(episode=q['episode'],side=q['side'],frame=q['frame'],step=q['step'],matched_actual=m['matched'],matched_previous_source_window=old['matched'],steer_target=q['desired_steer'],steer_prediction=float(p[0]),steer_error=abs(float(p[0])-q['desired_steer']),drive_target=drive,drive_prediction=float(p[1]),drive_error=abs(float(p[1])-drive))
        if m['matched']:
            r=refs[m['chosen']['reference_id']];case['reference_drive_error']=abs(float(refpred[1,r['cache_index']])-float(manifest[r['slot']-1]['desired_drive']))
        else:case['reference_drive_error']=''
        if key=='source_only':
            r=prev_rows[old['chosen']['reference_id']];source_only.append(dict(query_episode=q['episode'],query_step=q['step'],query_frame=q['frame'],source_reference_file=r['file'],source_reference_frame=r['frame'],source_reference_input_sha256=r['input_sha256'],actual_optimization_membership=any(x['input_sha256']==r['input_sha256'] for x in refs.values())))
        cases.append(case)
    parts=[]
    for ep in sorted({r['episode'] for r in cases}):
        allrows=[r for r in cases if r['episode']==ep]
        for name,selected in [('all',allrows),('matched',[r for r in allrows if r['matched_actual']]),('unmatched',[r for r in allrows if not r['matched_actual']])]:
            if selected:parts.append(dict(episode=ep,side=allrows[0]['side'],subset=name,frames=len(selected),steer_MAE=float(np.mean([r['steer_error'] for r in selected])),drive_MAE=float(np.mean([r['drive_error'] for r in selected]))))
    pool_drive={side:float(np.mean([abs(float(refpred[1,r['cache_index']])-float(manifest[r['slot']-1]['desired_drive'])) for r in refs.values() if r['side']==side])) for side in ('left','right','straight')}
    result=dict(status='secondary_descriptive;primary_not_changed',source_window_vs_actual512=comparisons,source_only_query_support=source_only,all_query_error_parts=parts,full512_drive_MAE=pool_drive,limits='previouswindow reference is a different sourcepool;sourceonlysupport identifies existing unoptimizedTRAINframes,not automatically optimal resampling or driving benefit;all/matched/unmatched are descriptive without new threshold search',training=0,neural_forwards=0,simulation=0);write(out,result)
    with (root/'all-query-errors.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--previous',required=True);a=p.parse_args();describe(a.run,a.previous)
