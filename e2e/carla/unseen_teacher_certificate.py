"""Read-only native quality certificate for diagnostic teacher paths,not TRAIN."""
import argparse,csv,json,math,pathlib,hashlib
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from state_probe_experiment import digest,write_json

def certify(root):
    root=pathlib.Path(root);out=root/'collection';catalog=json.loads((root/'catalog.json').read_text());cases={c['id']:c for c in catalog['cases']};results=json.loads((root/'results.json').read_text());meta=tomli.loads((out/'dataset.toml').read_text());partition=json.loads((root/'contract.json').read_text()).get('logical_split','train');assert meta['split']==partition and len(results)==4
    native={};actors=set();weather=None;attributes=None;physics=None;wd=md=0.;captures=0
    for r in results:
        ep=r['episode'];folder=out/'telemetry'/f'episode{ep}';fs=list(map(json.loads,(folder/'frames.jsonl').read_text().splitlines()));native[ep]=(folder,{f['frame']:f for f in fs});ready=json.loads((folder/'ready.json').read_text());info=json.loads((folder/'episode.json').read_text());ids={f['vehicle_id'] for f in fs}|{f['sensor_id'] for f in fs};assert len(ids)==2 and not ids&actors;actors|=ids
        a=info['actor_camera_attributes'];p=dict(info['vehicle_physics']);p['wheels']=[{k:v for k,v in w.items() if k!='position'} for w in p['wheels']]
        if attributes is None:attributes=a;physics=p
        assert a==attributes and p==physics
        for i,f in enumerate(fs):
            raw=(folder/f['raw_file']).read_bytes();rgb=(folder/f['rgb_file']).read_bytes();assert digest(folder/f['raw_file'])==f['raw_bgra_sha256'] and digest(folder/f['rgb_file'])==f['decoded_rgb_sha256'];assert np.frombuffer(raw,np.uint8).reshape(40,64,4)[:,:,:3][:,:,::-1].copy().tobytes()==rgb
            assert f['frame']==f['world_frame'] and abs(f['world_delta']-.05)<1e-6 and abs(f['image_timestamp']-f['world_elapsed'])<1e-6 and not f['external_dynamic_actors']
            if i:assert f['frame']==fs[i-1]['frame']+1
            if weather is None:weather=f['weather']
            wd=max(wd,max(abs(f['weather'][k]-v) for k,v in weather.items()));md=max(md,float(np.max(np.abs(np.asarray(f['vehicle_pose']['matrix'])@np.asarray(f['nominal_mount']['matrix'])-np.asarray(f['measurement_camera_pose']['matrix'])))))
        v=fs[-1]['route'];case=cases[r['case']];e=catalog['evaluation']
        if r['terminal']==1:assert v['s']>=case['goal_s']-e['goal_margin_m'] and v['goal_distance']<=e['goal_radius_m'] and abs(v['signed_cte'])<=e['goal_cte_m'] and abs(v['signed_heading'])<=math.radians(e['goal_heading_deg']) and v['recovery_time']>=0 and not r['collisions'] and not r['lane_invasions']
        captures+=len(fs)
    fs=list(csv.DictReader((out/'frames.csv').open()));cs=list(csv.DictReader((out/'control.csv').open()));assert len(fs)==len(cs)
    for f,c in zip(fs,cs):
        folder,frames=native[int(f['episode'])];s=frames[int(f['source_frame'])];t=frames[int(f['target_frame'])];assert t['frame']==s['frame']+1 and abs(t['image_timestamp']-s['image_timestamp']-.05)<1e-6
        rgb=(out/f['file']).read_bytes();assert rgb==(folder/s['rgb_file']).read_bytes();tensor=(np.frombuffer(rgb,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F');assert hashlib.sha256(tensor).hexdigest()==c['source_sha256']
        assert abs(float(f['speed'])-s['ground_speed'])<1e-6 and abs(float(c['previous_actual'])-s['applied_before_capture'][0])<1e-6
        applied=[float(c['executed_'+k]) for k in ('steer','throttle','brake')];assert max(abs(x-y) for x,y in zip(applied,t['applied_before_capture']))<1e-6 and c['driver']=='teacher'
    assert wd<=1e-4 and md<1e-3
    value=dict(captures=captures,source_observations=len(fs),weather_max_delta=wd,mount_max_matrix_delta=md,unique_actor_ids=len(actors),camera_and_physics_equal=True,all_source_target_and_control_chains_checked=True,all_BGRA_RGB_hashes_and_decoding_checked=True,strict_goal_geometry_checked=True,partition=partition,script_sha256=digest(__file__))
    write_json(root/'native-extra-certificate.json',value);print(json.dumps(value),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);certify(p.parse_args().root)
