#!/usr/bin/env python3
"""Opt-in checks against a dedicated real CARLA server, never a CI mock."""
import argparse
import json
import pathlib
import sys
from sidecar import CarlaEnvironment,parse_args


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--client-path',required=True)
    parser.add_argument('--port',type=int,default=25200)
    parser.add_argument('--output',required=True)
    options=parser.parse_args()
    sys.path.insert(0,str(pathlib.Path(options.client_path).resolve()))
    import carla
    records=[]
    for name in ('nonfinite_control','missing_camera'):
        args=parse_args(['--exclusive','--port',str(options.port),'--timeout','20','--expected-map','Town01'])
        env=CarlaEnvironment(args,carla)
        detected=False
        try:
            env.activate()
            frame=env.reset(47001,0,'infer')
            assert len(frame[-1])==64*40*3
            if name=='nonfinite_control':
                try:env.step((float('nan'),0.,0.))
                except ValueError:detected=True
            else:
                camera=next(actor for actor in env.actors if actor.type_id=='sensor.camera.rgb')
                camera.stop()
                env.args.timeout=2.
                try:env.capture()
                except TimeoutError:detected=True
        finally:
            env.close()
        # get_actors uses the client's last episode snapshot. Wait for the
        # restored async world to publish deletion before checking its cache.
        snapshot=env.world.wait_for_tick(5.)
        actors=env.world.get_actors()
        remaining=len(actors.filter('vehicle.*'))+len(actors.filter('sensor.*'))
        restored=not env.world.get_settings().synchronous_mode
        records.append({'case':name,'failure_detected':detected,'remaining_actors':remaining,
                        'async_settings_restored':restored,'cleanup_snapshot_frame':snapshot.frame})
        target=pathlib.Path(options.output);target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps({'backend':'actual CARLA 0.9.16','results':records},indent=2)+'\n')
        assert detected and remaining==0 and restored,records[-1]
    print(json.dumps(records),flush=True)


if __name__=='__main__':main()
