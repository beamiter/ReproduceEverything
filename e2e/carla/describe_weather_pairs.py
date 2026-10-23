"""Secondary descriptive checks from existing records; never alter the primary decision."""
import argparse,csv,json,pathlib,collections
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from state_probe_experiment import write_json


def describe(root):
    root=pathlib.Path(root);out=root/'secondary-description.json'
    if out.exists():raise ValueError('new secondary report required')
    native=json.loads((root/'native-analysis.json').read_text());ledger=list(csv.DictReader((root/'collection/ledger.csv').open()));shadows=list(csv.DictReader((root/'collection/shadows.csv').open()));n=len(ledger);frames={};teacher=[];pixels=[]
    for e in native['episodes']:
        ep=e['episode'];folder=root/f'collection/telemetry/episode{ep}';fs={f['frame']:f for f in map(json.loads,(folder/'frames.jsonl').read_text().splitlines())};frames[ep]=fs;rs=[r for r in ledger if int(r['episode'])==ep];states=[fs[int(rs[0]['source_frame'])]]+[fs[int(r['target_frame'])] for r in rs];teacher.append(dict(episode=ep,side=e['side'],profile=e['profile'],repeat=e['repeat'],steps=len(rs),simulated_seconds=float(rs[-1]['target_time'])-float(rs[0]['source_time']),route_progress=e['progress'],max_abs_cte=max(abs(f['route']['signed_cte']) for f in states),rms_cte=float(np.sqrt(np.mean([f['route']['signed_cte']**2 for f in states]))),max_abs_heading=max(abs(f['route']['signed_heading']) for f in states),rms_heading=float(np.sqrt(np.mean([f['route']['signed_heading']**2 for f in states]))),speed_min=min(f['ground_speed'] for f in states),speed_max=max(f['ground_speed'] for f in states),collisions=e['collisions'],lane_invasions=e['lane_invasions'],strict_goal=e['terminal']==1,teacher_window_complete=e['safe_window_complete']))
    for r in ledger:
        folder=root/f"collection/telemetry/episode{r['episode']}";s=frames[int(r['episode'])][int(r['source_frame'])];pixels.append(np.frombuffer((folder/s['rgb_file']).read_bytes(),np.uint8).astype(np.float32)/255)
    pixels=np.stack(pixels);byep={ep:[i for i,r in enumerate(ledger) if int(r['episode'])==ep][:10] for ep in range(1,9)};state_pairs=[];repeats=[]
    for p in native['pairs']:
        ia,ib=byep[p['aligned_episode']],byep[p['inherited_episode']];xyz=[];routes=[];times=[]
        for a,b in zip(ia,ib):
            ra,rb=ledger[a],ledger[b];fa=frames[int(ra['episode'])][int(ra['source_frame'])];fb=frames[int(rb['episode'])][int(rb['source_frame'])];xyz.append(max(abs(x-y) for x,y in zip(fa['vehicle_pose']['location'],fb['vehicle_pose']['location'])));routes.append(max(abs(fa['route'][k]-fb['route'][k]) for k in ('s','signed_cte','signed_heading')));times.append(abs(fa['image_timestamp']-fb['image_timestamp']))
        state_pairs.append(dict(side=p['side'],repeat=p['repeat'],source_world_xyz_max=max(xyz),source_route_fields_max=max(routes),absolute_image_time_difference_max=max(times),same_pixel_frames=int(np.all(pixels[ia]==pixels[ib],axis=1).sum())))
    names=['original12','control','fresh'];pred={name:np.fromfile(root/f'replay/{name}-predictions.f32',np.float32).reshape(2,n,order='F') for name in names}
    for side in ('left','right'):
        for profile in ('Town01_saved_full','Town02_saved_full'):
            es=sorted([e for e in native['episodes'] if e['side']==side and e['profile']==profile],key=lambda e:e['repeat']);a,b=[byep[e['episode']] for e in es];repeats.append(dict(side=side,profile=profile,RGB_RMS_mean=float(np.sqrt(np.mean((pixels[a]-pixels[b])**2,axis=1)).mean()),output_steer_MAE={name:float(np.mean(abs(values[0,a]-values[0,b]))) for name,values in pred.items()}))
    lat={name:np.asarray([float(r['latency_ms']) for r in shadows if r['model']==name]) for name in names};result=dict(status='secondary_descriptive_not_primary_decision',teacher_driving=teacher,crossweather_source_state_pairs=state_pairs,within_weather_two_repeat_variation=repeats,latency_ms={name:dict(calls=len(v),median=float(np.median(v)),p95=float(np.percentile(v,95)),maximum_including_cold_compile=float(max(v))) for name,v in lat.items()},limitations='teacher20steps/1second only,no autonomous model driving/fullroute score;absolute renderhistory/time and pixels not controlled;repeat and crossweather variation are descriptive only,not significance tests or unique effect estimates;latency excludes simulator/transport');write_json(out,result);print(json.dumps(dict(teacher_windows=len(teacher),all20steps=all(t['steps']==20 for t in teacher),max_pose_delta=max(p['source_world_xyz_max'] for p in state_pairs),fullgoal=sum(t['strict_goal'] for t in teacher))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();describe(a.run)
