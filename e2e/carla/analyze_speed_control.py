"""Score every registered speed-control DEV attempt; offline GT never feeds policy."""
import argparse,csv,json,math,pathlib
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from identifiability_audit import teacher
from sidecar import clipped_control,bounded_control
from state_probe_experiment import digest,write_json
from route_scenarios import angle
from weather_pair_sidecar import weather_readback_difference


def mean(values):return float(np.mean(values)) if values else None

def classify(valid,original,governor):
    if len(original)!=4 or len(governor)!=4:raise ValueError('all eight attempts required')
    if not valid:return 'inconclusive_pair_or_readiness_failure'
    if all(r['success'] for r in governor):return 'hybrid_DEV_goal_gate_passed_not_neural_E2E'
    a=mean([r['speed_mae'] for r in original]);b=mean([r['speed_mae'] for r in governor])
    if a is not None and a>0 and b<=.7*a:return 'speed_improved_but_longitudinal_error_alone_insufficient'
    return 'hybrid_goal_gate_failed_no_predefined_speed_effect'


def audit(root):
    root=pathlib.Path(root);out=root/'speed-analysis.json'
    if out.exists():raise ValueError('new analysis required; preserve original result')
    contract=json.loads((root/'contract.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
    for p,h in contract['inputs'].items():assert digest(p)==h,p
    native=json.loads((root/'native-analysis.json').read_text());assert native['all_native_checks_passed']
    replay=tomli.loads((root/'replay/proof.toml').read_text());assert replay['parameters_unchanged'] and replay['all_actual_input_hashes_match']
    catalog=json.loads((root/'catalog.json').read_text());cases={c['id']:c for c in catalog['cases']}
    rows=list(csv.DictReader((root/'collection/trace.csv').open()));details=[];episodes=[];initial={};max_weather=0.
    for result in native['episodes']:
        ep=result['episode'];folder=root/'collection/telemetry'/f'episode{ep}'
        frames=list(map(json.loads,(folder/'frames.jsonl').read_text().splitlines()));by={f['frame']:f for f in frames}
        ready=json.loads((folder/'ready.json').read_text());info=json.loads((folder/'episode.json').read_text());case=cases[result['case']]
        last=by[ready['final']['frame']];initial[(result['case'],result['seed'],result['mode'])]=last
        for f in frames:max_weather=max(max_weather,weather_readback_difference(f['weather'],protocol['weather_contract']))
        previous_s=ready['final']['s'];selected=[r for r in rows if int(r['episode'])==ep];errors=[]
        for r in selected:
            f=by[int(r['source_frame'])];previous_s=max(previous_s,f['route']['s']);raw=teacher(case,catalog,info,f,previous_s)
            desired=clipped_control(raw);limited=bounded_control(raw,f['applied_before_capture'][0],.05)
            raw_steer=float(r['raw_steer']);requested=[float(r['requested_'+k]) for k in ('steer','throttle','brake')]
            applied=[float(r['applied_'+k]) for k in ('steer','throttle','brake')];speed=float(r['speed'])
            if result['mode']=='governor':
                drive=max(-1.,min(.6,.7*(3.-speed)))
                assert max(abs(a-b) for a,b in zip(requested,[max(-.7,min(.7,raw_steer)),max(drive,0.),max(-drive,0.)]))<1e-6
            d=dict(episode=ep,case=result['case'],side=result['side'],mode=result['mode'],step=int(r['step']),
                source_frame=int(r['source_frame']),speed=speed,speed_error=abs(speed-3.),raw_steer=raw_steer,raw_drive=float(r['raw_drive']),
                teacher_raw_steer=raw[0],teacher_static_steer=desired[0],teacher_limited_steer=limited[0],
                steer_error=abs(raw_steer-desired[0]),applied_limited_steer_error=abs(applied[0]-limited[0]),
                requested_steer=requested[0],requested_drive=requested[1]-requested[2],applied_steer=applied[0],applied_drive=applied[1]-applied[2],
                source_cte=float(r['source_cte']),source_heading=float(r['source_heading']),source_s=float(r['source_s']),terminal=int(r['terminal']),
                source_sha256=r['source_sha256'],policy_input_sha256=r['policy_input_sha256'])
            details.append(d);errors.append(d)
        summary=dict(result,attempted=True,speed_mae=mean([r['speed_error'] for r in errors]),
            speed_max_error=max([r['speed_error'] for r in errors],default=None),
            steer_mae=mean([r['steer_error'] for r in errors]),steer_max_error=max([r['steer_error'] for r in errors],default=None),
            applied_limited_steer_mae=mean([r['applied_limited_steer_error'] for r in errors]),
            mean_speed=mean([r['speed'] for r in errors]),min_speed=min([r['speed'] for r in errors],default=None),
            max_speed=max([r['speed'] for r in errors],default=None),mean_cte=mean([abs(r['source_cte']) for r in errors]))
        episodes.append(summary)
    pairs=[]
    for a in [r for r in episodes if r['mode']=='normal']:
        b=next(r for r in episodes if r['mode']=='governor' and r['case']==a['case'] and r['seed']==a['seed'])
        af=initial[(a['case'],a['seed'],'normal')];bf=initial[(a['case'],a['seed'],'governor')]
        p=next(p for p in native['pairs'] if p['case']==a['case'] and p['seed']==a['seed'] and p['mode']=='governor')
        xyz=np.asarray(af['vehicle_pose']['location'])-np.asarray(bf['vehicle_pose']['location']);yaw=abs(angle(math.radians(af['vehicle_pose']['rotation_deg'][1]-bf['vehicle_pose']['rotation_deg'][1])))
        ad=[r for r in details if r['episode']==a['episode']];bd=[r for r in details if r['episode']==b['episode']];n=min(len(ad),len(bd))
        pairs.append(dict(case=a['case'],side=a['side'],seed=a['seed'],original_episode=a['episode'],governor_episode=b['episode'],
            state_delta=p['delta'],horizontal_location_delta=float(np.linalg.norm(xyz[:2])),xyz_delta=xyz.tolist(),yaw_delta_rad=yaw,
            initial_RGB_equal=af['decoded_rgb_sha256']==bf['decoded_rgb_sha256'],passed=p['passed'] and float(np.linalg.norm(xyz[:2]))<=.25 and yaw<=math.radians(1.5),
            speed_mae_original=a['speed_mae'],speed_mae_governor=b['speed_mae'],steer_mae_original=a['steer_mae'],steer_mae_governor=b['steer_mae'],
            common_window_steps=n,common_speed_mae_original=mean([r['speed_error'] for r in ad[:n]]),common_speed_mae_governor=mean([r['speed_error'] for r in bd[:n]]),
            common_steer_mae_original=mean([r['steer_error'] for r in ad[:n]]),common_steer_mae_governor=mean([r['steer_error'] for r in bd[:n]])))
    original=[r for r in episodes if r['mode']=='normal'];governor=[r for r in episodes if r['mode']=='governor']
    valid=all(r['ready'] for r in episodes) and all(p['passed'] for p in pairs)
    summary=[]
    for side in ('left','right','all'):
        for mode in ('normal','governor'):
            rs=[r for r in episodes if r['mode']==mode and (side=='all' or r['side']==side)]
            summary.append(dict(side=side,mode=mode,episodes=len(rs),successes=sum(r['success'] for r in rs),
                speed_mae=mean([r['speed_mae'] for r in rs if r['speed_mae'] is not None]),steer_mae=mean([r['steer_mae'] for r in rs if r['steer_mae'] is not None]),
                mean_route_completion=mean([r['route_completion'] for r in rs]),collisions=sum(r['collisions']>0 for r in rs),lane_invasions=sum(r['lane_invasions']>0 for r in rs),
                timeouts=sum(r['timeout'] for r in rs),recovered=sum(r['recovered'] for r in rs)))
    output=dict(status=classify(valid,original,governor),pair_and_readiness_valid=valid,counts=native['counts'],
        summary=summary,episodes=episodes,pairs=pairs,weather_max_delta=max_weather,replay=replay,
        checkpoint_sha256=digest(pathlib.Path(tomli.loads((root/'paths.toml').read_text())['checkpoint'])),
        model_weights_changed=False,main_teacher_actions=0,training=0,heldout=0,uploaded=False,pushed=False,
        limits='usedDEV8attempts,only2repeats/side; variable stopping times and actual images differ; common windows describe feedback trajectories,not matched states; GTteacher errors retrospective only; hybridgovernor not neuraldriveE2E; no uniquecause or newvisual/independenttest validation')
    write_json(out,output)
    with (root/'speed-errors.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]) if details else ['episode']);w.writeheader();w.writerows(details)
    print(json.dumps({k:output[k] for k in ('status','pair_and_readiness_valid','counts','summary')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();audit(a.run)
