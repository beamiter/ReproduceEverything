"""Summarize the frozen paired study; never collect, optimize, select or rewrite scores."""
import argparse,csv,json,math,pathlib
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli


def compare(root):
    study=pathlib.Path(root)/'learning';fit=tomli.loads((study/'fits/summary.toml').read_text());selection=json.loads((study/'selection.json').read_text());reports={};first={};arms={}
    updates=list(csv.DictReader((study/'fits/updates.csv').open()))
    assert len(updates)==2*fit['paired_updates']
    for a,b in zip(updates[::2],updates[1::2]):
        assert a['arm']=='1' and b['arm']=='2' and all(a[k]==b[k] for k in ('update','slot_order_sha256','images_exposed'))
    for name in ('control','fresh'):
        stage=study/('screen-'+name);report=json.loads((stage/'native-analysis.json').read_text());reports[name]=report
        outcome=json.loads((stage/'outcome.json').read_text());proof=tomli.loads((stage/'replay/proof.toml').read_text());assert outcome['status']=='bounded_complete' and all(s['exit']==0 for s in outcome['stages']) and proof['all_actual_input_hashes_match'] and proof['parameters_unchanged']
        rows=list(csv.DictReader((stage/'collection/trace.csv').open()));latency=np.asarray([float(r['latency_ms']) for r in rows]);episodes=report['episodes'];initial={}
        for e in episodes:
            ep=e['episode'];state=json.loads((stage/f'collection/telemetry/episode{ep}/ready.json').read_text())['final'];row=next(r for r in rows if int(r['episode'])==ep);image=np.fromfile(stage/'collection'/row['input_file'],dtype=np.float32)
            initial[(e['case'],e['seed'])]=(state,image,row)
        first[name]=initial
        arms[name]=dict(successes=sum(e['success'] for e in episodes),reset_count=len(episodes),ready=sum(e['ready'] for e in episodes),collision_episodes=sum(e['collisions']>0 for e in episodes),lane_episodes=sum(e['lane_invasions']>0 for e in episodes),timeouts=sum(e['timeout'] for e in episodes),summary=report['summary'],counts=report['counts'],replay=proof,latency_ms=dict(calls=len(rows),median=float(np.median(latency)),p95=float(np.percentile(latency,95)),max_including_cold_compilation=float(max(latency))),episodes=episodes)
    assert set(first['control'])==set(first['fresh']);pairs=[]
    limits=dict(speed=.15,s=.25,signed_cte=.06,signed_heading=math.radians(1.5),z=.02,pitch=.5,roll=.5)
    for key in sorted(first['control']):
        a,x,ra=first['control'][key];b,y,rb=first['fresh'][key];delta={k:abs(a[k]-b[k]) for k in limits};assert x.shape==y.shape==(64*40*3,)
        pairs.append(dict(case=key[0],seed=key[1],initial_state_delta=delta,within_original_pair_tolerances=all(delta[k]<=v for k,v in limits.items()),initial_RGB_MAE=float(np.mean(np.abs(x-y))),same_initial_input_hash=ra['policy_input_sha256']==rb['policy_input_sha256'],limitations='same readiness state/seed does not imply identical pixels or later closed-loop states'))
    return dict(arms=arms,training=dict(paired_updates=fit['paired_updates'],exposure_per_arm=fit['exposure_per_arm'],optimization_seconds=fit['optimization_seconds'],same_order_verified=True,results=fit['results']),selection=selection['selected'],initial_pairs=pairs,all_initial_pairs_within_original_tolerances=all(p['within_original_pair_tolerances'] for p in pairs),visual_trials_run=0 if not (study/'visual').exists() else None,future_trials_run=0 if not (study/'test').exists() else None,limitations='independent Town02 development diagnosis,not final test;single training initialization;correlated frames/repeated same roads;not unique causal attribution;latency includes Julia cold compilation and excludes rendering/transport')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=pathlib.Path(a.output)
    if out.exists():raise ValueError('new analysis output required;no overwriting old evidence')
    result=compare(a.study);out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(dict(success={k:f"{v['successes']}/{v['reset_count']}" for k,v in result['arms'].items()},selected=result['selection'],initial_pairs_passed=result['all_initial_pairs_within_original_tolerances'])))
