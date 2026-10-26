"""Deterministic full-case branch decomposition; no model execution or selection."""
import argparse, collections, csv, json, pathlib
import numpy as np


def summarize(rows):
    y=np.array([r['target_steer'] for r in rows],np.float32).astype(np.float64)
    names={'raw_original':'raw_original_steer','corrected_mirror':'corrected_mirror_steer','projected':'projected_steer'}
    arrays={k:np.array([r[v] for r in rows],np.float32).astype(np.float64) for k,v in names.items()}
    wrong=lambda a:(np.abs(y)>.02)&(np.abs(a)>.05)&(y*a<0)
    a,b,p=(arrays[k] for k in ('raw_original','corrected_mirror','projected'))
    return dict(samples=len(rows),episodes=len({r['episode'] for r in rows}),
        branches={k:dict(mae=float(np.mean(np.abs(v-y))),maximum_error=float(np.max(np.abs(v-y))),obvious_wrong_sign=int(wrong(v).sum()),
                    min=float(v.min()),max=float(v.max())) for k,v in arrays.items()},
        projected_wrong_original_direction_correct=int((wrong(p)&(a*y>0)).sum()),
        projected_wrong_both_branches_obviously_wrong=int((wrong(p)&wrong(a)&wrong(b)).sum()),
        original_correct_overridden_by_larger_bad_mirror=int((wrong(p)&(a*y>0)&(b*y<0)&(np.abs(b)>np.abs(a))).sum()),
        target_range=[float(y.min()),float(y.max())],
        reduction='Float64 metrics over reconstituted Float32 CSV values; no threshold changes')


def analyze(root):
    output=root/'branch-analysis.json'
    if output.exists():raise ValueError('preserve existing analysis')
    rows=list(csv.DictReader((root/'decomposition.csv').open()));assert len(rows)==1656
    groups=collections.defaultdict(list);episodes=collections.defaultdict(list)
    for r in rows:
        groups[(r['model'],r['role'],r['side'])].append(r)
        episodes[(r['model'],r['role'],r['side'],r['episode'])].append(r)
    result=dict(groups=[dict(model=k[0],role=k[1],side=k[2],**summarize(v)) for k,v in sorted(groups.items())],
        episodes=[dict(model=k[0],role=k[1],side=k[2],episode=k[3],**summarize(v)) for k,v in sorted(episodes.items())],
        caveat='raw branches are not independently supervised under projected loss; disabling one branch is an offline counterfactual, not a validated driving policy',
        next_hypothesis='test separate branch supervision versus combined-output-only supervision with otherwise matched conditions; NOT EXECUTED',
        gradients=0,optimizer_steps=0,CARLA_runs=0,heldout=0)
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'groups':len(groups),'episodes':len(episodes),'output':str(output)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();analyze(pathlib.Path(a.run).resolve())
