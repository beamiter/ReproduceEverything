#!/usr/bin/env python3
"""Two state-only earlier-landing calibrations;readiness thresholds unchanged."""
import argparse,json,pathlib,shutil,sys,signal
from state_probe_experiment import REPO,digest,write_json
from ready_experiment import verified_contract
from safety_event_experiment import run
from ready_gate import ReadyGate,readiness_failures

def freeze(root,study):
    if root.exists():raise ValueError('new output required')
    old=json.loads((study/'teacher-train/analysis.json').read_text());assert not old['accepted'];p=json.loads((study/'protocol.json').read_text());catalog=json.loads((study/'train-catalog.json').read_text());catalog['cases']=[c for c in catalog['cases'] if c['road_kind']!='straight']
    for c in catalog['cases']:c['probe_spawn_s']=2.5
    root.mkdir(parents=True);write_json(root/'catalog.json',catalog);inputs=[study/'protocol.json',study/'teacher-train/analysis.json',root/'catalog.json'];sources=list((REPO/'e2e/carla').glob('*.py'))+[REPO/'docs/CARLA_MULTIROAD_PREPARATION.md']
    plan=dict(question='same TRAINcurve seeds,earliernominal2.5 only;does extra room in original1.8..3.8 window permit three free aligned ticks?',cases=[c['id'] for c in catalog['cases']],seeds=p['teacher_seeds']['train'][:2],max_resets=2,max_preparation_ticks=32,main_steps=0,old_nominal_s=3.5,new_nominal_s=2.5,thresholds='unchanged center/assigned1.5degree/speed/fullpose/fullfootprint/3free',
        client=p['client'],map='Town01',container='juliafun-carla-multi-prepare-calibration-20261023',prior_accounted_bytes=p['prior_accounted_bytes'],max_new_bytes=2147483648,min_free_bytes=16106127360,training=0,policy_forwards=0,heldout=0,inputs={str(x):digest(x) for x in inputs},sources={str(x.relative_to(REPO)):digest(x) for x in sources})
    write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for x in sources:
        d=root/'source'/x.relative_to(REPO);d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(x,d)
    print('Frozen2calibrationresets,32prep,0main/forwards/fit;onlynominal3.5->2.5',flush=True)

def collect(root):
    p=verified_contract(root);sys.path.insert(0,p['client']);import carla
    from ready_sidecar import ReadyEnvironment
    from sidecar import parse_args
    env=None;results=[]
    try:
        env=ReadyEnvironment(parse_args(['--port','25200','--exclusive','--expected-map','Town01','--timeout','25']),carla,json.loads((root/'catalog.json').read_text()),root/'calibration',prep_ticks=32,rollin_deadline=28);env.activate()
        for case,seed in zip(p['cases'],p['seeds']):
            env.reset_route(seed,case,'collect');row=dict(case=case,seed=seed,episode=env.reset_count,**env.preparation_result);results.append(row);write_json(root/'results.json',results);print(json.dumps(dict(case=case,ready=env.gate.ready,ticks=env.gate.ticks,final=env.preparation_result['final'],failures=env.gate.last_failures)),flush=True)
    finally:
        if env is not None:env.close()

def audit(root):
    p=verified_contract(root,archived_sources=True);results=json.loads((root/'results.json').read_text());catalog={c['id']:c for c in json.loads((root/'catalog.json').read_text())['cases']};assert len(results)==2;captures=0
    for r in results:
        d=root/'calibration'/('episode'+str(r['episode']));frames=list(map(json.loads,(d/'frames.jsonl').read_text().splitlines()));rows=list(map(json.loads,(d/'preparation.jsonl').read_text().splitlines()));g=ReadyGate(32);assert len(frames)==28+len(rows)<=60
        for row in rows:
            fail=readiness_failures(row['measured'],catalog[r['case']],r['settled']);g.observe(row['measured']['frame'],fail,row['phase']=='verify');assert fail==row['failures'] and g.ready==row['ready']
        assert g.ready==r['ready']
        for f in frames:assert digest(d/f['raw_file'])==f['raw_bgra_sha256'] and digest(d/f['rgb_file'])==f['decoded_rgb_sha256'] and f['frame']==f['world_frame'] and not f['external_dynamic_actors']
        captures+=len(frames)
    cleanup=json.loads((root/'calibration/session-cleanup.json').read_text());assert cleanup==dict(resets=2,actors_remaining=0,settings_restored=True,weather_restored=True);accepted=all(r['ready'] for r in results);value=dict(accepted=accepted,resets=2,ready=sum(r['ready'] for r in results),camera_captures=captures,results=results,main_steps=0,model_forwards=0,training=0,cleanup=cleanup,limits='state-only calibration on TRAIN geometry,no model performance or added learning data')
    write_json(root/'analysis.json',value);print(json.dumps({k:value[k] for k in ('accepted','resets','ready','camera_captures')}),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--action',required=True,choices=['freeze','run','collect','audit']);a.add_argument('--output',required=True);a.add_argument('--study');o=a.parse_args();r=pathlib.Path(o.output).resolve();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if o.action=='freeze':freeze(r,pathlib.Path(o.study).resolve())
    elif o.action=='collect':collect(r)
    elif o.action=='audit':audit(r)
    else:run(r,collector='multiroad_prepare_calibration.py',audit_fn=audit,budget_root=r.parent)
