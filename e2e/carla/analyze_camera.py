"""Read-only raw-sensor, pairing and policy consistency audit. No simulations/fits."""
from pathlib import Path
import argparse
import json,csv,sys,hashlib,itertools,subprocess,math
import numpy as np
try:
    import tomllib as tomli
except ImportError:
    import tomli
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run',required=True,help='completed camera_experiment.py output')
parser.add_argument('--output',required=True,help='empty local analysis directory')
args=parser.parse_args()
run=Path(args.run).resolve();root=Path(args.output).resolve()
if not (run/'outcome.json').is_file():parser.error('completed native run required')
if root.exists() and any(root.iterdir()):parser.error('analysis output must be empty')
root.mkdir(parents=True,exist_ok=True)
from camera_metrics import near_repeatability
from sidecar import bounded_control
sha=lambda b:hashlib.sha256(b).hexdigest()
summary=tomli.loads((run/'episodes/summary.toml').read_text());assert summary['completed']==24
data={};videos=[];captures=policy_frames=0;queue_stale=queue_drops=0;timestamp_error=0.;mount_errors=[]
for row in summary['results']:
    folder=run/'episodes'/f"{row['profile']}-{row['case_id']}-r{row['repetition']}";sensor=folder/'sensor'
    info=json.loads((sensor/'episode.json').read_text());meta=[json.loads(x) for x in (sensor/'frames.jsonl').read_text().splitlines()]
    assert len(meta)==68 and sum(x['phase']=='warmup' for x in meta)==28
    by_frame={x['frame']:x for x in meta};images={}
    queue_drops+=max(m['queue']['queue_drops'] for m in meta)
    for m in meta:
        captures+=1;assert m['world_frame']==m['frame'];error=abs(m['image_timestamp']-m['world_elapsed']);timestamp_error=max(timestamp_error,error);assert error<=1e-6
        queue_stale+=m['queue']['stale_discarded'];assert m['queue']['arrival_monotonic']<=m['queue']['matched_at'] and m['queue']['sensor_id']==m['sensor_id']
        bgra=(sensor/m['raw_file']).read_bytes();rgb=(sensor/m['rgb_file']).read_bytes();assert len(bgra)==64*40*4 and sha(bgra)==m['raw_bgra_sha256']
        decoded=np.frombuffer(bgra,np.uint8).reshape(40,64,4)[:,:,:3][:,:,::-1].copy();assert decoded.tobytes()==rgb and sha(rgb)==m['decoded_rgb_sha256']
        images[m['frame']]=decoded
        body=np.array(m['vehicle_pose']['matrix']);mount=np.array(m['nominal_mount']['matrix']);camera=np.array(m['measurement_camera_pose']['matrix'])
        mount_errors.append(float(np.linalg.norm((body@mount)[:3,3]-camera[:3,3])))
    rows=list(csv.DictReader((folder/'policy.csv').open()));assert len(rows)==40 and row['steps']==40
    used=[];pixels=[];prior=0.
    for i,r in enumerate(rows,1):
        source,target=int(r['source_frame']),int(r['target_frame']);assert target==source+1 and source in by_frame and target in by_frame
        if i>1:assert source==int(rows[i-2]['target_frame'])
        m=by_frame[source];n=by_frame[target];assert int(r['command'])==2 and abs(float(r['speed'])-m['ground_speed'])<1e-5
        image=images[source]
        with (folder/('frame'+str(i).zfill(5)+'.ppm')).open('rb') as f:
            assert f.readline()==b'P6\n' and f.readline()==b'64 40\n' and f.readline()==b'255\n';assert f.read()==image.tobytes()
        tensor=(image.astype(np.float32)/np.float32(255)).transpose(2,0,1).tobytes();assert sha(tensor)==r['policy_sha256']
        request=tuple(float(r['requested_'+k]) for k in ('steer','throttle','brake'));executed=tuple(float(r['executed_'+k]) for k in ('steer','throttle','brake'))
        assert max(abs(a-b) for a,b in zip(executed,bounded_control(request,prior,.05)))<1e-5
        assert max(abs(a-b) for a,b in zip(executed,n['applied_before_capture']))<1e-5;prior=executed[0]
        raw=[float(r['raw_network_steer']),float(r['raw_network_drive'])];mapped=[max(-.7,min(.7,raw[0])),max(0,min(.6,raw[1])),max(0,min(1,-raw[1]))]
        assert max(abs(mapped[j]-float(r['shadow_'+k])) for j,k in enumerate(('steer','throttle','brake')))<1e-6
        used.append(m);pixels.append(image);policy_frames+=1
    cleanup=json.loads((sensor/'cleanup.json').read_text());assert cleanup==dict(actors_remaining=0,settings_restored=True,weather_restored=True)
    data[(row['case_id'],row['profile'],row['repetition'])]=dict(folder=folder,info=info,meta=meta,used=used,rows=rows,images=np.stack(pixels),actions=np.array([[float(r['raw_network_steer']),float(r['raw_network_drive'])] for r in rows]))
    path=folder/'camera.mp4';p=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames','-show_entries','format=size,duration','-of','json',str(path)],capture_output=True,text=True,check=True)
    d=json.loads(p.stdout);assert not p.stderr and int(d['streams'][0]['nb_read_frames'])==40;videos.append(dict(path=str(path.resolve()),sha256=sha(path.read_bytes()),**d))
def pose_delta(a,b,key):
    p=max(float(np.linalg.norm(np.array(x[key]['location'])-y[key]['location'])) for x,y in zip(a,b))
    angle=max(float(np.max(np.abs((np.array(x[key]['rotation_deg'])-y[key]['rotation_deg']+180)%360-180))) for x,y in zip(a,b))
    return dict(max_position_m=p,max_rotation_deg=angle)
def compare(a,b):
    am,bm=a['used'],b['used'];condition={}
    for k in ['vehicle_pose','measurement_camera_pose','camera_rpc_pose']:condition[k]=pose_delta(am,bm,k)
    velocity=max(float(np.linalg.norm(np.array(x['vehicle_velocity'])-y['vehicle_velocity'])) for x,y in zip(am,bm));condition['max_velocity_difference']=velocity
    condition['max_angular_velocity_difference']=max(float(np.linalg.norm(np.array(x['vehicle_angular_velocity'])-y['vehicle_angular_velocity'])) for x,y in zip(am,bm))
    condition['max_acceleration_difference']=max(float(np.linalg.norm(np.array(x['vehicle_acceleration'])-y['vehicle_acceleration'])) for x,y in zip(am,bm))
    condition['camera_snapshot_available']=all(x['camera_snapshot_pose'] is not None for x in am+bm)
    if condition['camera_snapshot_available']:condition['camera_snapshot_pose']=pose_delta(am,bm,'camera_snapshot_pose')
    condition['spectator_pose']=pose_delta(am,bm,'spectator_pose')
    condition['warmup_vehicle_pose']=pose_delta(a['meta'][:28],b['meta'][:28],'vehicle_pose')
    condition['warmup_measurement_camera_pose']=pose_delta(a['meta'][:28],b['meta'][:28],'measurement_camera_pose')
    pose_keys=['vehicle_pose','measurement_camera_pose','camera_rpc_pose','spectator_pose','warmup_vehicle_pose','warmup_measurement_camera_pose']+(['camera_snapshot_pose'] if condition['camera_snapshot_available'] else [])
    pose_ok=all(condition[k]['max_position_m']<=1e-5 and condition[k]['max_rotation_deg']<=1e-4 for k in pose_keys)
    controls=max(abs(float(x[p+k])-float(y[p+k])) for x,y in zip(a['rows'],b['rows']) for p in ['requested_','executed_'] for k in ['steer','throttle','brake'])
    condition['max_control_difference']=controls
    condition['weather_equal']=all(x['weather']==y['weather'] for x,y in zip(am,bm));condition['settings_equal']=all(x['world_settings']==y['world_settings'] for x,y in zip(am,bm))
    condition['camera_attributes_equal']=a['info']['actor_camera_attributes']==b['info']['actor_camera_attributes'] and a['info']['requested_camera']==b['info']['requested_camera']
    condition['vehicle_attributes_physics_equal']=all(a['info'][k]==b['info'][k] for k in ['vehicle_attributes','vehicle_physics'])
    condition['no_external_dynamic_actors']=all(not x['external_dynamic_actors'] for x in am+bm)
    condition['actor_inventory_types_equal']=all(x['actor_types']==y['actor_types'] for x,y in zip(am,bm))
    condition['nominal_mount_equal']=all(x['nominal_mount']==y['nominal_mount'] for x,y in zip(am,bm))
    condition['no_queue_drops']=all(x['queue']['queue_drops']==0 for x in a['meta']+b['meta'])
    condition['all_lights_frozen_green']=all(l['frozen'] and 'Green' in l['state'] for d in [a,b] for l in d['info']['traffic_lights'])
    times=lambda ms:np.array([x['image_timestamp']-ms[0]['image_timestamp'] for x in ms])
    condition['max_relative_timestamp_difference']=float(np.max(np.abs(times(am)-times(bm))))
    condition['absolute_world_time_offset']=bm[0]['world_elapsed']-am[0]['world_elapsed'];condition['absolute_platform_time_offset']=bm[0]['platform_timestamp']-am[0]['platform_timestamp']
    condition['warmup_equal']=sum(x['phase']=='warmup' for x in a['meta'])==sum(x['phase']=='warmup' for x in b['meta'])==28
    eligible=pose_ok and velocity<=1e-5 and controls<=1e-6 and condition['max_relative_timestamp_difference']<=1e-6 and all(condition[k] for k in ['weather_equal','settings_equal','camera_attributes_equal','vehicle_attributes_physics_equal','no_external_dynamic_actors','all_lights_frozen_green','warmup_equal','actor_inventory_types_equal','nominal_mount_equal','no_queue_drops'])
    x,y=a['images'],b['images'];delta=np.abs(x.astype(np.int16)-y.astype(np.int16));sq=(delta.astype(np.float64)/255)**2
    pixel=dict(mse=float(sq.mean()),p99_abs_dn=float(np.percentile(delta,99)),max_abs_dn=int(delta.max()),mean_abs_dn=float(delta.mean()),changed_pixel_fraction=float(np.mean(np.any(delta!=0,axis=-1))),
        region_mse={name:float(sq[:,start:stop].mean()) for name,start,stop in [('top_0_12',0,12),('middle_12_32',12,32),('bottom_32_40',32,40)]},max_frame_mse=float(np.max(np.mean(sq,axis=(1,2,3)))))
    energy=np.sort(sq.ravel());pixel['top1percent_squared_error_fraction']=float(energy[-max(1,int(np.ceil(len(energy)*.01))):].sum()/energy.sum()) if energy.sum() else 0.
    difference=np.abs(a['actions']-b['actions']);mean_action=difference.mean(axis=0).tolist();max_action=difference.max(axis=0).tolist()
    shadow=lambda d:np.array([[float(r['shadow_'+k]) for k in ('steer','throttle','brake')] for r in d['rows']])
    shadow_difference=np.abs(shadow(a)-shadow(b))
    equal_rgb=sum(x['decoded_rgb_sha256']==y['decoded_rgb_sha256'] for x,y in zip(am,bm));equal_bgra=sum(x['raw_bgra_sha256']==y['raw_bgra_sha256'] for x,y in zip(am,bm))
    return dict(conditions=condition,measured_reset_conditions_match=bool(eligible),strict_full_scene_equivalence=False,uncontrolled=['absolute world/platform time','engine exposure/sky/foliage/render internal history'],
        pixels=pixel,raw_rgb_equal_frames=equal_rgb,raw_bgra_equal_frames=equal_bgra,mean_abs_raw_action_difference=mean_action,max_abs_raw_action_difference=max_action,
        mean_abs_shadow_control_difference=shadow_difference.mean(axis=0).tolist(),max_abs_shadow_control_difference=shadow_difference.max(axis=0).tolist(),
        exact_pixel_repeat=bool(eligible and equal_rgb==equal_bgra==40),near_numeric_repeat=bool(eligible and near_repeatability(pixel,mean_action,max_action)))
pairs={};profiles={}
for profile in ['baseline','cloudless','no_postprocess','cloudless_no_postprocess']:
    profiles[profile]={}
    for case in ['left_center','right_center']:
        rs=[]
        for i,j in itertools.combinations([1,2,3],2):
            d=compare(data[(case,profile,i)],data[(case,profile,j)]);pairs[f'{profile}/{case}/{i}-{j}']=d;rs.append(d)
        profiles[profile][case]=dict(pair_count=3,eligible_pairs=sum(r['measured_reset_conditions_match'] for r in rs),exact_pass=all(r['exact_pixel_repeat'] for r in rs),near_pass=all(r['near_numeric_repeat'] for r in rs),
            mean_mse=float(np.mean([r['pixels']['mse'] for r in rs])),max_p99_dn=max(r['pixels']['p99_abs_dn'] for r in rs),max_action_mean=max(max(r['mean_abs_raw_action_difference']) for r in rs),max_action_difference=max(max(r['max_abs_raw_action_difference']) for r in rs),
            equal_rgb_frames=sum(r['raw_rgb_equal_frames'] for r in rs),compared_frames=120)
    profiles[profile]['all_cases_exact']=all(profiles[profile][case]['exact_pass'] for case in ['left_center','right_center'])
    profiles[profile]['all_cases_near']=all(profiles[profile][case]['near_pass'] for case in ['left_center','right_center'])
edges={}
for case in ['left_center','right_center']:
    for repetition in [1,2,3]:
        for pa,pb,expected in [('baseline','cloudless','weather.cloudiness'),('baseline','no_postprocess','camera.enable_postprocess_effects'),('cloudless','cloudless_no_postprocess','camera.enable_postprocess_effects'),('no_postprocess','cloudless_no_postprocess','weather.cloudiness')]:
            a,b=data[(case,pa,repetition)],data[(case,pb,repetition)];diff=[]
            for k in a['used'][0]['weather']:
                if a['used'][0]['weather'][k]!=b['used'][0]['weather'][k]:diff.append('weather.'+k)
            for k in a['info']['requested_camera']:
                if a['info']['requested_camera'][k]['value']!=b['info']['requested_camera'][k]['value']:diff.append('camera.'+k)
            d=compare(a,b);edges[f'{case}/r{repetition}/{pa}->{pb}']=dict(declared_differences=diff,expected_difference=expected,single_factor_verified=diff==[expected],
                vehicle_pose=d['conditions']['vehicle_pose'],measurement_camera_pose=d['conditions']['measurement_camera_pose'],max_control_difference=d['conditions']['max_control_difference'],
                absolute_time_offset=d['conditions']['absolute_world_time_offset'],full_scene_equivalence=False)
assert all(v['single_factor_verified'] for v in edges.values())
result=dict(episodes=24,captures=captures,policy_frames=policy_frames,fits=0,heldout=False,queue_stale=queue_stale,queue_drop_count=queue_drops,max_image_world_timestamp_error=timestamp_error,
    max_measurement_vs_nominal_mount_position_error=max(mount_errors),profiles=profiles,pairs=pairs,single_factor_edges=edges,scope='all scripted diagnostic controls; image/3D consistency,not learned driving evaluation')
(root/'METRICS.json').write_text(json.dumps(result,indent=2)+'\n');(root/'video-validation.json').write_text(json.dumps(videos,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='pairs'},indent=2))
