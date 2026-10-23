"""Verify native directed source/action/feedback and warmup telemetry; never fits."""
import argparse,collections,csv,hashlib,json,math,pathlib
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from control_diagnostics import audit_dataset
from train_support import weather
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--collection',required=True);p.add_argument('--catalog',required=True);p.add_argument('--output',required=True);a=p.parse_args();root=pathlib.Path(a.collection)
    rows,episodes=audit_dataset(root/'data');meta=tomli.loads((root/'data/dataset.toml').read_text());catalog=json.loads(pathlib.Path(a.catalog).read_text());timing=list(csv.DictReader((root/'timing.csv').open()));assert len(episodes)==len(meta['results'])==6 and len(rows)==len(timing)<=600
    reports=[];all_actors=[];total_captures=0;camera_attributes=[];physics=[]
    for ep in range(1,7):
        folder=root/'telemetry'/('episode'+str(ep));info=json.loads((folder/'episode.json').read_text());reset=json.loads((folder/'reset.json').read_text());frames=[json.loads(x) for x in (folder/'frames.jsonl').read_text().splitlines()];source=episodes[ep];record=meta['results'][ep-1];expected_seed=321011 if ep<=3 else 321012
        assert record['seed']==reset['seed']==expected_seed and record['case']==reset['case']==catalog['cases'][ep-1]['id']
        assert sum(x['phase']=='warmup' for x in frames)==28 and sum(x['phase']=='control' for x in frames)==record['steps']<=100
        assert len(frames)==28+record['steps'];total_captures+=len(frames);index={x['frame']:x for x in frames};ids={x['vehicle_id'] for x in frames};sensors={x['sensor_id'] for x in frames};assert len(ids)==len(sensors)==1
        assert not set(ids|sensors)&set(all_actors);all_actors.extend(ids|sensors);camera_attributes.append(info['actor_camera_attributes'])
        intrinsic=dict(info['vehicle_physics']);intrinsic['wheels']=[{k:v for k,v in w.items() if k!='position'} for w in intrinsic['wheels']];physics.append(intrinsic)
        attrs=info['actor_camera_attributes'];assert info['profile']=='baseline' and float(attrs['image_size_x'])==64 and float(attrs['image_size_y'])==40 and float(attrs['fov'])==90 and float(attrs['sensor_tick'])==0
        expected=weather(expected_seed);weather_error=0.;mount_error=0.
        for f in frames:
            raw=(folder/f['raw_file']).read_bytes();rgb=(folder/f['rgb_file']).read_bytes();assert len(rgb)==7680 and len(raw)==10240
            assert hashlib.sha256(raw).hexdigest()==f['raw_bgra_sha256'] and hashlib.sha256(rgb).hexdigest()==f['decoded_rgb_sha256']
            decoded=np.frombuffer(raw,np.uint8).reshape(40,64,4)[:,:,:3][:,:,::-1].copy().tobytes();assert decoded==rgb
            assert f['frame']==f['world_frame'] and abs(f['image_timestamp']-f['world_elapsed'])<1e-6 and abs(f['world_delta']-.05)<1e-6
            assert not f['external_dynamic_actors'] and f['world_settings']['synchronous_mode']
            for field,value in expected.items():
                key={'sun_altitude':'sun_altitude_angle','sun_azimuth':'sun_azimuth_angle'}.get(field,field);weather_error=max(weather_error,abs(f['weather'][key]-value))
            body=np.asarray(f['vehicle_pose']['matrix']);mount=np.asarray(f['nominal_mount']['matrix']);cam=np.asarray(f['measurement_camera_pose']['matrix']);mount_error=max(mount_error,float(np.max(np.abs(body@mount-cam))))
            if f['phase']=='warmup':assert f['applied_before_capture']==[0.,0.,1.]
        assert weather_error<1e-4 and mount_error<1e-3
        for c,t in zip([x for x in rows if int(x['episode'])==ep],[x for x in timing if int(x['episode'])==ep]):
            s=index[int(c['source_frame'])];n=index[int(c['target_frame'])];assert t['source_frame']==c['source_frame'] and t['target_frame']==c['target_frame']
            assert abs(float(t['source_time'])-s['image_timestamp'])<1e-6 and abs(float(t['target_time'])-n['image_timestamp'])<1e-6 and abs(n['image_timestamp']-s['image_timestamp']-.05)<1e-5
            assert (root/'data'/c['file']).read_bytes()==(folder/s['rgb_file']).read_bytes()
            assert max(abs(n['applied_before_capture'][i]-float(c['executed_'+k])) for i,k in enumerate(('steer','throttle','brake')))<1e-5
        if ep<6:assert not json.loads((folder/'reset-cleanup.json').read_text())['remaining']
        reports.append(dict(episode=ep,case=record['case'],seed=expected_seed,samples=len(source),captures=len(frames),warmup=28,vehicle_id=next(iter(ids)),sensor_id=next(iter(sensors)),max_expected_vs_measured_weather_delta=weather_error,max_mount_matrix_delta=mount_error,result=record))
    assert all(x==camera_attributes[0] for x in camera_attributes) and all(x==physics[0] for x in physics)
    cleanup=json.loads((root/'telemetry/session-cleanup.json').read_text());assert cleanup['actors_remaining']==0 and cleanup['settings_restored'] and cleanup['weather_restored'];assert total_captures<=768
    out=dict(episodes=reports,labelled_frames=len(rows),unique_native_captures=total_captures,warmup_captures=168,all_native_proofs_passed=True,formal_camera_equal_all_resets=True,physics_equal_all_resets=True,initialization='no prefix/replay; frozen learner actions and real new sensor feedback',cleanup=cleanup,training=0,model_evaluation=0,heldout=0,old_anchor_full3d_missing=True,old_weather_is_seed_expected_only=True)
    pathlib.Path(a.output).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='episodes'},indent=2))
if __name__=='__main__':main()
