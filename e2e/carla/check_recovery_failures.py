#!/usr/bin/env python3
"""Opt-in real recovery backend failure checks, no mocked simulator success."""
import argparse,json,pathlib,sys
from recovery_sidecar import RecoveryEnvironment
from sidecar import parse_args

def main():
    p=argparse.ArgumentParser();p.add_argument('--client-path',required=True);p.add_argument('--catalog',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();sys.path.insert(0,str(pathlib.Path(a.client_path).resolve()))
    import carla
    manifest=json.loads(pathlib.Path(a.catalog).read_text());records=[]
    for case in ('nonfinite_batch_control','missing_camera','training_rollout_in_infer'):
        env=RecoveryEnvironment(parse_args(['--exclusive','--port','25200','--timeout','20','--expected-map','Town01']),carla,manifest)
        detected=False
        try:
            env.activate();frame=env.reset_route(130001,'center','infer');before=frame[0]
            try:
                if case=='nonfinite_batch_control':env.advance((float('nan'),0.,0.))
                elif case=='training_rollout_in_infer':env.rollout((0.,.2,0.))
                else:
                    next(x for x in env.actors if x.type_id=='sensor.camera.rgb').stop();env.args.timeout=2.;env.capture()
            except (ValueError,TimeoutError):detected=True
            after=env.world.get_snapshot().frame
            if case!='missing_camera':assert after==before,'rejected command unexpectedly ticked world'
        finally:env.close()
        snapshot=env.world.wait_for_tick(5.);actors=env.world.get_actors();remaining=len(actors.filter('vehicle.*'))+len(actors.filter('sensor.*'))
        record=dict(case=case,detected=detected,actors_remaining=remaining,async_restored=not env.world.get_settings().synchronous_mode,
                    source_frame=before,frame_after_failure=after,cleanup_frame=snapshot.frame)
        records.append(record);pathlib.Path(a.output).write_text(json.dumps(records,indent=2)+'\n')
        assert detected and remaining==0 and record['async_restored'],record
    print(json.dumps(records),flush=True)
if __name__=='__main__':main()
