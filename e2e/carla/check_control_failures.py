#!/usr/bin/env python3
"""Run existing real failures and verify new collect-only, non-mutating queries."""
import argparse,json,pathlib,sys
from check_recovery_failures import main as base_checks
from recovery_sidecar import RecoveryEnvironment
from sidecar import parse_args

def main():
    p=argparse.ArgumentParser();p.add_argument('--client-path',required=True);p.add_argument('--catalog',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    # Same argument schema; retain exact old native checks before adding two.
    base_checks();records=json.loads(pathlib.Path(a.output).read_text())
    sys.path.insert(0,str(pathlib.Path(a.client_path).resolve()));import carla
    manifest=json.loads(pathlib.Path(a.catalog).read_text())
    for case in ('teacher_info_in_infer','virtual_history_no_tick'):
        env=RecoveryEnvironment(parse_args(['--exclusive','--port','25200','--timeout','20','--expected-map','Town01']),carla,manifest)
        detected=False
        try:
            env.activate();frame=env.reset_route(360001,'center','collect' if case=='virtual_history_no_tick' else 'infer');before=frame[0]
            if case=='teacher_info_in_infer':
                try:env.teacher_info()
                except ValueError:detected=True
            else:
                original=env.teacher_info();variants=[env.teacher_info(x) for x in (-.3,0.,.3)]
                assert all(x[:6]==original[:6] and x[10:]==original[10:] for x in variants)
                assert env.teacher_info()==original
                assert max(x[6] for x in variants)-min(x[6] for x in variants)>=.1
                detected=True
            after=env.world.get_snapshot().frame;assert after==before
        finally:env.close()
        snapshot=env.world.wait_for_tick(5.);actors=env.world.get_actors();remaining=len(actors.filter('vehicle.*'))+len(actors.filter('sensor.*'))
        record=dict(case=case,detected=detected,actors_remaining=remaining,async_restored=not env.world.get_settings().synchronous_mode,
            source_frame=before,frame_after_check=after,cleanup_frame=snapshot.frame)
        records.append(record);pathlib.Path(a.output).write_text(json.dumps(records,indent=2)+'\n')
        assert detected and not remaining and record['async_restored']
    print(json.dumps(records),flush=True)
if __name__=='__main__':main()
