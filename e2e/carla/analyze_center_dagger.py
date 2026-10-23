"""Verify learner-controlled TRAIN labels and the absence of teacher actions."""
import argparse,csv,json,pathlib,hashlib,collections
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from ready_gate import ReadyGate,readiness_failures
from sidecar import bounded_control,clipped_control


def audit(root):
    root=pathlib.Path(root);plan=json.loads((root/'contract.json').read_text());collection=root/'collection';meta=tomli.loads((collection/'dataset.toml').read_text());frames=list(csv.DictReader((collection/'frames.csv').open()));controls=list(csv.DictReader((collection/'control.csv').open()));pred=list(csv.DictReader((collection/'predictions.csv').open()));catalog={c['id']:c for c in json.loads((root/'catalog.json').read_text())['cases']}
    count=plan['max_resets'];assert meta['split']=='train' and len(meta['results'])==count and len(frames)==len(controls)==len(pred)==meta['samples']<=count*200
    native={};capture_count=prep_count=0
    for ep,result in enumerate(meta['results'],1):
        assert result['case']==plan['case_ids'][ep-1] and result['seed']==plan['seeds'][ep-1]
        folder=collection/'telemetry'/('episode'+str(ep));rows=list(map(json.loads,(folder/'frames.jsonl').read_text().splitlines()));ps=list(map(json.loads,(folder/'preparation.jsonl').read_text().splitlines()));ready=json.loads((folder/'ready.json').read_text());assert len(rows)==28+len(ps)+result['steps'] and len(ps)<=32 and result['steps']<=200
        gate=ReadyGate(32)
        for p in ps:
            fail=readiness_failures(p['measured'],catalog[result['case']],ready['settled']);gate.observe(p['measured']['frame'],fail,p['phase']=='verify');assert gate.ready==p['ready'] and fail==p['failures']
        assert gate.ready==result['ready'];byframe={r['frame']:r for r in rows};native[ep]=(folder,byframe)
        assert abs(meta['episode_initial_steering'][ep-1]-byframe[ready['final']['frame']]['applied_before_capture'][0])<1e-6
        for r in rows:
            raw=(folder/r['raw_file']).read_bytes();rgb=(folder/r['rgb_file']).read_bytes();assert hashlib.sha256(raw).hexdigest()==r['raw_bgra_sha256'] and hashlib.sha256(rgb).hexdigest()==r['decoded_rgb_sha256'] and np.frombuffer(raw,np.uint8).reshape(40,64,4)[:,:,:3][:,:,::-1].copy().tobytes()==rgb
            assert r['frame']==r['world_frame'] and abs(r['image_timestamp']-r['world_elapsed'])<1e-6 and not r['external_dynamic_actors']
        capture_count+=len(rows);prep_count+=len(ps)
    error=collections.defaultdict(list);high=collections.Counter();unique=collections.defaultdict(set)
    for f,c,p in zip(frames,controls,pred):
        assert all(f[k]==c[k] for k in ('file','episode','source_frame','target_frame')) and all(f[k]==p[k] for k in ('episode','source_frame')) and c['driver']=='learner'
        ep=int(f['episode']);folder,byframe=native[ep];s=byframe[int(f['source_frame'])];t=byframe[int(f['target_frame'])];assert t['frame']==s['frame']+1 and abs(t['image_timestamp']-s['image_timestamp']-.05)<1e-6
        rgb=(collection/f['file']).read_bytes();assert rgb==(folder/s['rgb_file']).read_bytes();tensor=(np.frombuffer(rgb,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F');assert hashlib.sha256(tensor).hexdigest()==c['source_sha256']==p['source_sha256']
        context=np.asarray([np.float32(f['speed'])/np.float32(8),0,1,0],np.float32).tobytes();assert hashlib.sha256(tensor+context).hexdigest()==p['policy_input_sha256']
        triple=lambda prefix:tuple(float(c[prefix+k]) for k in ('steer','throttle','brake'))
        for a,b in ((triple('desired_'),clipped_control(triple('raw_'))),(triple('recommended_'),bounded_control(triple('raw_'),float(c['previous_actual']),.05)),(triple('executed_'),bounded_control(triple('requested_'),float(c['previous_actual']),.05)),(triple('executed_'),t['applied_before_capture'])):assert max(abs(x-y) for x,y in zip(a,b))<1e-6
        steer,drive=float(p['steer']),float(p['drive']);assert max(abs(a-b) for a,b in zip(triple('requested_'),(max(-.7,min(.7,steer)),max(0.,min(.6,drive)),max(0.,min(1.,-drive)))))<1e-6
        assert abs(float(c['previous_actual'])-s['applied_before_capture'][0])<1e-6 and abs(float(f['speed'])-s['ground_speed'])<1e-5
        side=catalog[meta['scenario_ids'][ep-1]]['side'];error[side].append(abs(float(c['desired_steer'])-steer));unique[side].add(c['source_sha256']);high[side]+=abs(s['route']['signed_cte'])>=.2
    cleanup=json.loads((collection/'telemetry/session-cleanup.json').read_text());assert cleanup==dict(resets=count,actors_remaining=0,settings_restored=True,weather_restored=True)
    accepted=all(r['ready'] and r['steps']>=plan.get('min_source_observations_per_episode',24) and r['collisions']==0 for r in meta['results']) and all(len(unique[s])>=plan.get('min_unique_per_side',64) for s in {c['side'] for c in catalog.values()})
    report=dict(accepted=accepted,status='TRAIN_learner_data_valid' if accepted else 'TRAIN_data_gate_failed',results=meta['results'],counts=dict(resets=count,source_observations=len(frames),online_model_forwards=len(pred),camera_captures=capture_count,preparation_ticks=prep_count),teacher_main_actions=0,label_source='current-state shadow teacher,not executed',side_teacher_vs_learner_mae={s:float(np.mean(v)) for s,v in error.items()},high_cte_frames=dict(high),unique_images={s:len(v) for s,v in unique.items()},cleanup=cleanup,training=0,heldout=0,limits='TRAIN learner rollouts with teacher labels;successes not independent model-validation claims')
    (root/'native-analysis.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();audit(a.run)
