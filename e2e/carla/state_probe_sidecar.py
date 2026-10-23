#!/usr/bin/env python3
"""Bounded hypothesis-development telemetry: teacher drives, models never actuate."""
import argparse,json,math,pathlib,random,signal,sys
from sidecar import parse_args,emit_frame
from directed_sidecar import DirectedEnvironment
from route_scenarios import project

def probe_point(points,s):
    if not math.isfinite(s) or not 0<=s<=points[-1]['s']:raise ValueError('invalid diagnostic spawn arc')
    a,b=next((a,b) for a,b in zip(points,points[1:]) if a['s']<=s<=b['s']);t=(s-a['s'])/(b['s']-a['s'])
    return dict(a,x=a['x']+t*(b['x']-a['x']),y=a['y']+t*(b['y']-a['y']),z=a['z']+t*(b['z']-a['z']),yaw=math.degrees(math.atan2(b['y']-a['y'],b['x']-a['x'])),s=s)

class StateProbeEnvironment(DirectedEnvironment):
    MAX_RESETS=12
    def seeded_weather(self,rng):
        # New reset seeds are identities, not independent weather conditions.
        return super().seeded_weather(random.Random(321012))
    def route_spawn_point(self,case):
        p=probe_point(case['points'],float(case['probe_spawn_s']));self.previous_s=p['s'];return p
    def reset_route(self,seed,case_id,mode):
        frame=super().reset_route(seed,case_id,mode)
        before=self.last_snapshot;actor=before.find(self.vehicle.id);transform=actor.get_transform();yaw=math.radians(transform.rotation.yaw)
        velocity=self.carla.Vector3D(x=3*math.cos(yaw),y=3*math.sin(yaw),z=0)
        record=dict(warmup_last_frame=frame[0],warmup_last_time=frame[1],requested_world_velocity=[velocity.x,velocity.y,velocity.z],method='one set_target_velocity after28 brake-held warmup; one zero-control preparation physics step counts as action1',driver='teacher after preparation; shadow policies cannot actuate',warmup_terminal=self.latest_metrics['terminal'])
        if self.latest_metrics['terminal']!=0:
            record['preparation_skipped_terminal']=True
        else:
            self.vehicle.set_target_velocity(velocity);self.phase='prepare';self.action_index=1
            frame=self.rollout((0.,0.,0.));record.update(prepared_frame=frame[0],prepared_time=frame[1],prepared_speed=frame[4])
        (self.audit_root/'launch.json').write_text(json.dumps(record,indent=2)+'\n');return frame
    def teacher_step(self):
        if self.action_index>=100:raise ValueError('100 post-warmup action cap includes preparation')
        self.phase='control';self.action_index+=1;return self.advance(())

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--catalog',required=True);p.add_argument('--audit-output',required=True);a,rest=p.parse_known_args();args=parse_args(rest)
    import carla
    env=None;signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        env=StateProbeEnvironment(args,carla,json.loads(pathlib.Path(a.catalog).read_text()),a.audit_output);env.activate();print('READY JFRECOVERY1 '+args.version,flush=True)
        for line in sys.stdin:
            parts=line.split()
            if parts[:1]==['RESET_RECOVERY'] and len(parts)==4:frame=env.reset_route(int(parts[1]),parts[2],parts[3])
            elif parts==['LABEL_INFO']:
                print('LABELINFO '+' '.join(str(x) for x in env.teacher_info()),flush=True);continue
            elif parts==['STEP']:frame=env.teacher_step()
            elif parts==['CLOSE']:env.close();env=None;print('CLOSED',flush=True);break
            else:raise ValueError('state probe only accepts reset,current labels,teacher STEP,close; no policy controls')
            emit_frame(frame,sys.stdout.buffer);r=env.latest_metrics
            print('RECOVERY '+' '.join(str(x) for x in (env.case['command'],r['s'],r['total'],r['goal_distance'],r['signed_cte'],r['signed_heading'],r['recovery_time'],r['terminal'],*env.applied_control)),flush=True)
    except Exception as exc:
        print('ERROR '+type(exc).__name__+' '+str(exc).replace('\n',' ')[:400],flush=True);return 1
    finally:
        if env is not None:env.close()
    return 0
if __name__=='__main__':raise SystemExit(main())
