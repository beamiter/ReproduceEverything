#!/usr/bin/env python3
"""TRAIN-only real-camera telemetry; baseline camera and physical controls unchanged."""
import argparse,json,pathlib,signal,sys
from sidecar import parse_args,emit_frame
from camera_audit_sidecar import CameraAuditEnvironment

class DirectedEnvironment(CameraAuditEnvironment):
    MAX_RESETS=6
    def __init__(self,args,carla,manifest,output):
        super().__init__(args,carla,manifest,'baseline',output)
        self.session_root=self.audit_root;self.reset_count=0
    def reset_route(self,seed,case_id,mode):
        if mode!='collect' or self.reset_count>=self.MAX_RESETS:raise ValueError('directed reset limit or mode')
        previous_root=self.audit_root;previous_ids=[a.id for a in self.actors]
        self.audit_log.close();self.reset_count+=1;self.audit_root=self.session_root/('episode'+str(self.reset_count));self.audit_root.mkdir(exist_ok=False)
        self.audit_log=(self.audit_root/'frames.jsonl').open('w');self.receipts={};self.capture_index=0;self.phase='warmup';self.action_index=0;self.episode_info_saved=False
        (self.audit_root/'reset.json').write_text(json.dumps(dict(episode=self.reset_count,case=case_id,seed=seed,previous_actor_ids=previous_ids,initialization='full new vehicle/sensor reset; no control prefix'),indent=2)+'\n')
        frame=super().reset_route(seed,case_id,mode)
        remaining=set(a.id for a in self.world.get_actors())&set(previous_ids)
        if previous_ids:(previous_root/'reset-cleanup.json').write_text(json.dumps(dict(previous_actor_ids=previous_ids,remaining=list(remaining)),indent=2)+'\n')
        if remaining:raise RuntimeError('previous reset actors remain')
        return frame
    def close(self):
        try:super().close()
        finally:
            (self.session_root/'session-cleanup.json').write_text(json.dumps(dict(resets=self.reset_count,actors_remaining=len(self.actors),settings_restored=not self.settings_changed,weather_restored=not self.weather_changed),indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--catalog',required=True);p.add_argument('--audit-output',required=True);opts,rest=p.parse_known_args();args=parse_args(rest)
    import carla
    env=None;signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        env=DirectedEnvironment(args,carla,json.loads(pathlib.Path(opts.catalog).read_text()),opts.audit_output);env.activate();print('READY JFRECOVERY1 '+args.version,flush=True)
        for line in sys.stdin:
            parts=line.split()
            if parts[:1]==['RESET_RECOVERY'] and len(parts)==4:frame=env.reset_route(int(parts[1]),parts[2],parts[3])
            elif parts[:1]==['LABEL_INFO'] and len(parts)==1:
                print('LABELINFO '+' '.join(str(x) for x in env.teacher_info()),flush=True);continue
            elif parts[:1]==['ROLL'] and len(parts)==4:
                if env.action_index>=100:raise ValueError('100 action limit per reset')
                env.phase='control';env.action_index+=1;frame=env.rollout(tuple(float(x) for x in parts[1:]))
            elif parts==['CLOSE']:env.close();env=None;print('CLOSED',flush=True);break
            else:raise ValueError('directed TRAIN transport only supports reset,label,learner roll,close')
            emit_frame(frame,sys.stdout.buffer);m=env.latest_metrics
            print('RECOVERY '+' '.join(str(x) for x in (env.case['command'],m['s'],m['total'],m['goal_distance'],m['signed_cte'],m['signed_heading'],m['recovery_time'],m['terminal'],*env.applied_control)),flush=True)
    except Exception as exc:
        print('ERROR '+type(exc).__name__+' '+str(exc).replace('\n',' ')[:400],flush=True);return 1
    finally:
        if env is not None:env.close()
    return 0
if __name__=='__main__':raise SystemExit(main())
