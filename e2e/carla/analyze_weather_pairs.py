"""Native weather readback/teacher-only audit, then fixed paired error analysis."""
import argparse,csv,json,math,pathlib,collections
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from state_probe_experiment import write_json
from ready_experiment import verified_contract
from ready_gate import ReadyGate,readiness_failures
from sidecar import clipped_control,bounded_control
from weather_pair_sidecar import weather_readback_difference,weather_case_id


def decision(differences):
    # delta=Town01aligned error minus Town02inherited error, lower is better.
    if len(differences)!=4 or {(d['side'],d['repeat']) for d in differences}!={(s,r) for s in ('left','right') for r in (1,2)}:raise ValueError('all4predeclared pairs required')
    if all(x['delta']<=-.03 for x in differences if x['side']=='left') and all(x['delta']<=.01 for x in differences if x['side']=='right'):return 'supports_local_weather_bundle_effect'
    if all(abs(x['delta'])<.01 for x in differences):return 'no_large_weather_effect_in_this_diagnostic'
    return 'mixed_or_inconclusive'


def audit(root):
    root=pathlib.Path(root);plan=verified_contract(root,archived_sources=True);protocol=json.loads((root/'protocol.json').read_text());catalog={c['id']:c for c in json.loads((root/'catalog.json').read_text())['cases']};data=root/'collection';meta=tomli.loads((data/'summary.toml').read_text());ledger=list(csv.DictReader((data/'ledger.csv').open()));shadows=list(csv.DictReader((data/'shadows.csv').open()));assert len(meta['results'])==8 and meta['samples']==len(ledger)<=160 and len(shadows)==3*len(ledger) and meta['model_parameters_unchanged'] and not meta['model_driving'];native={};info_all=[];actual=[];captures=preps=0;readback=0.;actorids=set()
    for ep,(result,expected) in enumerate(zip(meta['results'],plan['episodes']),1):
        case=catalog[result['case']];assert case['side']==expected['side'] and result['seed']==expected['seed'] and result['case']==weather_case_id(expected['side'],expected['profile']);folder=data/f'telemetry/episode{ep}';frames=list(map(json.loads,(folder/'frames.jsonl').read_text().splitlines()));ps=list(map(json.loads,(folder/'preparation.jsonl').read_text().splitlines()));ready=json.loads((folder/'ready.json').read_text());info=json.loads((folder/'episode.json').read_text());by={f['frame']:f for f in frames};native[ep]=(folder,by);gate=ReadyGate(32)
        for p in ps:fail=readiness_failures(p['measured'],case,ready['settled']);gate.observe(p['measured']['frame'],fail,p['phase']=='verify');assert gate.ready==p['ready'] and fail==p['failures']
        assert gate.ready==result['ready'] and len(ps)==result['preparation_ticks']<=32 and len(frames)==28+len(ps)+result['teacher_steps'] and result['teacher_steps']<=20 and info['weather_contract']==case['weather_contract'];ids={f['vehicle_id'] for f in frames}|{f['sensor_id'] for f in frames};assert len(ids)==2 and not ids&actorids;actorids|=ids
        for f in frames:
            raw=(folder/f['raw_file']).read_bytes();rgb=(folder/f['rgb_file']).read_bytes();import hashlib
            assert hashlib.sha256(raw).hexdigest()==f['raw_bgra_sha256'] and hashlib.sha256(rgb).hexdigest()==f['decoded_rgb_sha256'] and np.frombuffer(raw,np.uint8).reshape(40,64,4)[:,:,:3][:,:,::-1].copy().tobytes()==rgb and f['frame']==f['world_frame'] and abs(f['image_timestamp']-f['world_elapsed'])<1e-6 and not f['external_dynamic_actors'];readback=max(readback,weather_readback_difference(f['weather'],case['weather_contract']));assert abs(f['world_delta']-.05)<1e-6
        physical=dict(info['vehicle_physics']);physical['wheels']=[{k:v for k,v in w.items() if k!='position'} for w in physical['wheels']];info_all.append(dict(camera=info['actor_camera_attributes'],physics=physical,mount=frames[0]['nominal_mount'],settings=info['world_settings']));captures+=len(frames);preps+=len(ps);actual.append(dict(episode=ep,**expected,ready=ready['ready'],initial=ready['final'],teacher_steps=result['teacher_steps'],safe_window_complete=result['ready'] and result['teacher_steps']==20 and result['collisions']==0 and result['lane_invasions']==0,collisions=result['collisions'],lane_invasions=result['lane_invasions'],terminal=result['terminal'],progress=result['final_s']-result['initial_s'],final_cte=result['final_cte'],final_heading=result['final_heading'],weather_contract=case['weather_contract']))
    assert all(x==info_all[0] for x in info_all) and captures<=640
    for i,r in enumerate(ledger):
        ep=int(r['episode']);folder,by=native[ep];s=by[int(r['source_frame'])];t=by[int(r['target_frame'])];assert t['frame']==s['frame']+1 and abs(t['image_timestamp']-s['image_timestamp']-.05)<1e-6;rgb=(folder/s['rgb_file']).read_bytes();tensor=(np.frombuffer(rgb,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F');import hashlib
        assert hashlib.sha256(tensor).hexdigest()==r['source_sha256'];context=np.asarray([np.float32(r['speed'])/np.float32(8),0,1,0],np.float32).tobytes();h=hashlib.sha256(tensor+context).hexdigest();ss=shadows[3*i:3*i+3];assert [x['model'] for x in ss]==['original12','control','fresh'] and all(x['policy_input_sha256']==h and x['source_sha256']==r['source_sha256'] and x['source_frame']==r['source_frame'] and x['episode']==r['episode'] for x in ss)
        triple=lambda prefix:tuple(float(r[prefix+k]) for k in ('steer','throttle','brake'))
        for a,b in [(triple('desired_'),clipped_control(triple('raw_'))),(triple('recommended_'),bounded_control(triple('raw_'),float(r['previous_actual']),.05)),(triple('executed_'),triple('recommended_')),(triple('executed_'),t['applied_before_capture'])]:assert max(abs(x-y) for x,y in zip(a,b))<1e-6
        assert abs(float(r['previous_actual'])-s['applied_before_capture'][0])<1e-6 and abs(float(r['speed'])-s['ground_speed'])<1e-5 and int(r['command'])==2
    pairs=[]
    for side in ('left','right'):
        for repeat in (1,2):
            pair=[x for x in actual if x['side']==side and x['repeat']==repeat];a=next(x for x in pair if x['profile']=='Town01_saved_full');b=next(x for x in pair if x['profile']=='Town02_saved_full');delta={k:abs(a['initial'][k]-b['initial'][k]) for k in ('speed','s','signed_cte','signed_heading','z','pitch','roll')};limits=dict(speed=.15,s=.25,signed_cte=.06,signed_heading=math.radians(1.5),z=.02,pitch=.5,roll=.5);pairs.append(dict(side=side,repeat=repeat,aligned_episode=a['episode'],inherited_episode=b['episode'],delta=delta,passed=all(delta[k]<=v for k,v in limits.items())))
    cleanup=json.loads((data/'telemetry/session-cleanup.json').read_text());assert cleanup==dict(resets=8,actors_remaining=0,settings_restored=True,weather_restored=True);accepted=all(x['ready'] and x['safe_window_complete'] for x in actual) and all(p['passed'] for p in pairs);write_json(root/'native-analysis.json',dict(accepted=accepted,counts=dict(resets=8,ready=sum(x['ready'] for x in actual),source_observations=len(ledger),online_model_forwards=len(shadows),camera_captures=captures,preparation_ticks=preps),weather_readback_max_delta=readback,episodes=actual,pairs=pairs,all_native_checks_passed=True,cleanup=cleanup,model_main_actions=0,teacher_main_actions=len(ledger),training=0,heldout=0,limits='teacher20stepwindow,not learned driving or fullroute success;weatherDEV,not futuretest'));print(json.dumps(dict(native_gate=accepted,weather_max_delta=readback,resets=8,sources=len(ledger),pairs=[p['passed'] for p in pairs])))


def compare(root):
    root=pathlib.Path(root);out=root/'comparison.json'
    if out.exists():raise ValueError('no repeated/replaced comparison')
    report=json.loads((root/'native-analysis.json').read_text());proof=tomli.loads((root/'replay/proof.toml').read_text());assert proof['parameters_unchanged'] and proof['all_actual_context_hashes_match'];rows=list(csv.DictReader((root/'collection/ledger.csv').open()));n=len(rows);models={};paired_images=[]
    byep={ep:[i for i,r in enumerate(rows) if int(r['episode'])==ep] for ep in range(1,9)};pixels=[]
    for r in rows:
        file=root/f"collection/telemetry/episode{r['episode']}/frame{int(r['source_frame']):08d}.rgb";pixels.append(np.frombuffer(file.read_bytes(),np.uint8).astype(np.float32)/255)
    pixels=np.stack(pixels);target=np.asarray([float(r['desired_steer']) for r in rows])
    for pair in report['pairs']:
        ia,ib=byep[pair['aligned_episode']][:10],byep[pair['inherited_episode']][:10];assert len(ia)==len(ib)==10
        paired_images.append(dict(side=pair['side'],repeat=pair['repeat'],RGB_RMS_mean=float(np.sqrt(np.mean((pixels[ia]-pixels[ib])**2,axis=1)).mean()),target_MAE_delta=float(np.mean(np.abs(target[ia]-target[ib])))))
    for name in proof['model_names']:
        pred=np.fromfile(root/f'replay/{name}-predictions.f32',np.float32).reshape(2,n,order='F');dense=np.fromfile(root/f'replay/{name}-dense48.f32',np.float32).reshape(48,n,order='F').T;conv=np.fromfile(root/f'replay/{name}-conv3.f32',np.float32).reshape(640,n,order='F').T;differences=[];episodes=[]
        for e in report['episodes']:
            ids=byep[e['episode']][:10];error=pred[0,ids]-target[ids];episodes.append(dict(episode=e['episode'],side=e['side'],repeat=e['repeat'],profile=e['profile'],samples=len(ids),MAE=float(np.mean(np.abs(error))),max_error=float(np.max(np.abs(error))),mean_signed_error=float(np.mean(error)),mean_prediction=float(np.mean(pred[0,ids])),mean_target=float(np.mean(target[ids])),obvious_opposite=int(((target[ids]*pred[0,ids]<0)&(np.abs(target[ids])>.02)&(np.abs(pred[0,ids])>.05)).sum())))
        for pair in report['pairs']:
            ia,ib=byep[pair['aligned_episode']][:10],byep[pair['inherited_episode']][:10];ea=next(e for e in episodes if e['episode']==pair['aligned_episode']);eb=next(e for e in episodes if e['episode']==pair['inherited_episode']);differences.append(dict(side=pair['side'],repeat=pair['repeat'],aligned_MAE=ea['MAE'],inherited_MAE=eb['MAE'],delta=ea['MAE']-eb['MAE'],output_steer_MAE=float(np.mean(np.abs(pred[0,ia]-pred[0,ib]))),dense48_RMS_mean=float(np.sqrt(np.mean((dense[ia]-dense[ib])**2,axis=1)).mean()),conv3_RMS_mean=float(np.sqrt(np.mean((conv[ia]-conv[ib])**2,axis=1)).mean())))
        models[name]=dict(episodes=episodes,pairs=differences,predeclared_decision=decision(differences) if report['accepted'] else 'native_gate_failed_no_effect_claim')
    result=dict(native_gate=report['accepted'],weather_readback_max_delta=report['weather_readback_max_delta'],models=models,paired_images=paired_images,primary=models['fresh']['predeclared_decision'],teacher_safe_windows=sum(x['safe_window_complete'] for x in report['episodes']),fullroute_or_model_success_claim=False,proof=proof,training=0,new_learning=0,limits='four-weather-field bundle only,two repeats/side;pixels not identical;teacher-driven states,not model closed-loop improvement;old scores unchanged');write_json(out,result);print(json.dumps(dict(primary=result['primary'],fresh_pairs=models['fresh']['pairs'],teacher_safe_windows=result['teacher_safe_windows'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--compare',action='store_true');a=p.parse_args();compare(a.run) if a.compare else audit(a.run)
