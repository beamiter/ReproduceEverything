#!/usr/bin/env python3
"""Small deterministic real-physics command timing/sign audit, no neural training."""
import argparse,json,pathlib,sys,math,hashlib
from sidecar import parse_args,bounded_control
from route_sidecar import RouteEnvironment

def run(args):
    sys.path.insert(0,str(pathlib.Path(args.client_path).resolve()))
    import carla
    manifest=json.loads(pathlib.Path(args.catalog).read_text())
    case=next(c for c in manifest['cases'] if c['id']=='clear_straight')
    case=dict(case,id='center',points=[p for p in case['points'] if p['road']==0],goal_s=30.)
    manifest=dict(manifest,cases=[case])
    results=[];root=pathlib.Path(args.output);root.mkdir(parents=True,exist_ok=True)
    for transport in ('direct','batch'):
        for sign in (-1,1):
            cfg=parse_args(['--exclusive','--port','25200','--expected-map','Town01','--timeout','20'])
            env=RouteEnvironment(cfg,carla,manifest)
            rows=[]
            try:
                env.activate();frame=env.reset_route(79001,'center','infer')
                yaw0=env.last_snapshot.find(env.vehicle.id).get_transform().rotation.yaw
                for step in range(90):
                    source=frame[0];sourcehash=hashlib.sha256(frame[-1]).hexdigest()
                    steer=sign*.15 if 50<=step<60 else 0.
                    drive=.7*(3.-frame[4]);requested=(steer,max(drive,0),max(-drive,0))
                    submitted=bounded_control(requested,env.previous_steer,.05)
                    if transport=='direct':frame=env.step(requested)
                    else:
                        control=carla.VehicleControl(steer=submitted[0],throttle=submitted[1],brake=submitted[2])
                        replies=env.client.apply_batch_sync([carla.command.ApplyVehicleControl(env.vehicle.id,control)],False)
                        if any(r.error for r in replies):raise RuntimeError(str([r.error for r in replies]))
                        env.previous_steer=submitted[0];env.applied_control=submitted;frame=env.capture()
                    actor=env.last_snapshot.find(env.vehicle.id);yaw=actor.get_transform().rotation.yaw
                    cached=env.vehicle.get_control()
                    rows.append(dict(step=step,source_frame=source,target_frame=frame[0],command=list(submitted),
                        cached=[cached.steer,cached.throttle,cached.brake],speed=frame[4],
                        yaw_delta=math.degrees(math.atan2(math.sin(math.radians(yaw-yaw0)),math.cos(math.radians(yaw-yaw0)))),
                        yaw_rate=actor.get_angular_velocity().z,source_rgb_sha256=sourcehash,target_rgb_sha256=hashlib.sha256(frame[-1]).hexdigest()))
                assert all(r['target_frame']==r['source_frame']+1 for r in rows)
                errors=[max(abs(a-b) for a,b in zip(r['command'],r['cached'])) for r in rows]
                onset=next((r['step']-50 for r in rows[50:] if abs(r['yaw_rate'])>.1),None)
                results.append(dict(transport=transport,sign=sign,rows=rows,cached_mismatch_frames=sum(e>1e-5 for e in errors),
                    first_physical_yaw_response_ticks=onset,final_yaw_delta=rows[-1]['yaw_delta']))
            finally:env.close()
            (root/'diagnostics.json').write_text(json.dumps(results,indent=2)+'\n')
            print({k:v for k,v in results[-1].items() if k!='rows'},flush=True)
    for transport in ('direct','batch'):
        pair=[r for r in results if r['transport']==transport]
        assert all(r['sign']*r['final_yaw_delta']>1 for r in pair),'steering sign did not produce expected physical yaw'
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--client-path',required=True);p.add_argument('--catalog',required=True);p.add_argument('--output',required=True)
    run(p.parse_args())
