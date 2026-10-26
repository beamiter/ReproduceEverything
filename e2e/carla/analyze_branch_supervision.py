"""Check composed-output gate; branch fitting/cancellation is diagnostic only."""
import argparse, json, pathlib
try:
    import tomllib
except ImportError:
    import tomli as tomllib
from reflection_experiment import gate


def assess(results):
    if len(results)!=2 or [r['arm'] for r in results]!=['mean_only','separate']:
        raise ValueError('fixed two arm order')
    if not all(r['inference_projection'] and r['parameters']==36626 for r in results):
        raise ValueError('same projected architecture required')
    for field in ('updates','sample_exposure','cnn_view_exposure','initial_parameter_sha256'):
        if results[0][field]!=results[1][field]:raise ValueError('unmatched '+field)
    adapted=[dict(final=dict(development=r['final']['development']['composed'])) for r in results]
    return gate(adapted)


def analyze(root):
    output=root/'branch-comparison.json'
    if output.exists():raise ValueError('preserve analysis')
    s=tomllib.loads((root/'fits/summary.toml').read_text());decision=assess(s['results'])
    original=json.loads((root/'offline-analysis.json').read_text())
    if decision['accepted']!=original['accepted'] or decision['decisions']!=original['decisions']:
        raise ValueError('gate routing changed')
    rows=[]
    for r in s['results']:
        for role in ('train','development'):
            for side in ('left','right'):
                d=r['final'][role]
                rows.append(dict(arm=r['arm'],role=role,side=side,
                    composed=d['composed']['parts'][side],original=d['original_branch']['parts'][side],
                    corrected_mirror=d['corrected_mirror_branch']['parts'][side],cancellation=d['cancellation'][side]))
    value=dict(gate=decision,rows=rows,inference_same=True,weights_selected=False,CARLA=0,heldout=0,
        caveat='repeatedly used DEV40; branch fit and loss cancellation are manipulation checks,not independent generalization or closed-loop evidence')
    output.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps({'accepted':decision['accepted'],'groups':len(rows)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();analyze(pathlib.Path(a.run).resolve())
