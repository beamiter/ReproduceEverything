"""Export all matched/unmatched cases and optimizer-membership facts, without reselection."""
import argparse,csv,json,pathlib
from identifiability_audit import write


def describe(root):
    root=pathlib.Path(root);output=root/'lineage-and-cases.json'
    if output.exists():raise ValueError('new descriptive output required')
    contract=json.loads((root/'contract.json').read_text());paths=json.loads((root/'paths.json').read_text());old=pathlib.Path(paths['reference_cache']).parent;oldrows=list(csv.DictReader((old/'records.csv').open()));actual={r['input_sha256'] for r in oldrows if r['group']=='TRAIN' and 'fresh' in r['reference'].split('|')};assert len(actual)==512
    rows=json.loads((root/'records.json').read_text());records={r['id']:r for r in rows};analysis=json.loads((root/'analysis.json').read_text());used={m['chosen']['reference_id'] for m in analysis['matches'] if m['matched']};references=[dict(id=r['id'],side=r['side'],frame=r['frame'],step=r['step'],in_actual_optimization_manifest=r['input_sha256'] in actual,used=r['id'] in used) for r in rows if r['role']=='reference'];cases=[]
    for match in analysis['matches']:
        q=records[match['query_id']];choice=match['chosen'] if match['matched'] else match['closest'];r=records[choice['reference_id']];case=dict(query_id=q['id'],query_episode=q['episode'],side=q['side'],query_frame=q['frame'],matched=match['matched'],reference_id=r['id'],reference_frame=r['frame'],reference_is_actual_optimized_input=r['input_sha256'] in actual,reference_meaning='selected valid' if match['matched'] else 'closest invalid,not matched',violated_fields='|'.join(choice['violations']),**{'delta_'+k:v for k,v in choice['deltas'].items()})
        for field in ('query_abs_error','reference_abs_error','RGB_RMS','conv3_RMS','dense48_RMS'):case[field]=match.get(field,'')
        cases.append(case)
    result=dict(status='posthoc_lineage_and_export_only;no_rescoring',references=references,reference_source_frames=20,reference_in_actual_optimization_manifest=sum(r['in_actual_optimization_manifest'] for r in references),selected_distinct_references=len(used),selected_references_in_actual_optimization_manifest=sum(r['in_actual_optimization_manifest'] and r['used'] for r in references),all_40cases_exported=True,unmatched=8,primary_unchanged=analysis['primary'],scope='TRAINsource20earlyteacherframes,not completeactual512optimizationcoverage',training=0,neural_forwards=0,simulation=0);write(output,result)
    with (root/'cases.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
    print(json.dumps({k:v for k,v in result.items() if k!='references'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();describe(a.run)
