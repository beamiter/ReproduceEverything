#!/usr/bin/env python3
"""Single-road recovery transport. Truth is evaluator/teacher data, never model input."""
import argparse,json,math,pathlib,signal,sys
from sidecar import parse_args,emit_frame,bounded_control
from route_sidecar import RouteEnvironment
from route_scenarios import project,angle

class RecoveryEnvironment(RouteEnvironment):
    def __init__(self,args,carla,manifest):
        super().__init__(args,carla,manifest)
        self.recovery_hold=0;self.recovered_at=-1.;self.episode_ticks=0
        self.transport=manifest.get('control_transport','direct')
        if self.transport not in ('direct','batch'):raise ValueError('unknown control transport')
    def reset_route(self,seed,case_id,mode):
        self.recovery_hold=0;self.recovered_at=-1.;self.episode_ticks=-28
        frame=super().reset_route(seed,case_id,mode)
        self.episode_ticks=0;self.recovery_hold=0;self.recovered_at=-1.
        return frame
    def metrics(self,speed):
        actor=self.last_snapshot.find(self.vehicle.id);t=actor.get_transform();p=t.location
        cte,s,heading=project(self.case['points'],p.x,p.y,self.previous_s)
        # Signed perpendicular distance to local segment, separate from arc.
        points=self.case['points'];a,b=min(zip(points,points[1:]),key=lambda pair:abs((pair[0]['s']+pair[1]['s'])/2-s))
        signed=-(p.x-a['x'])*math.sin(heading)+(p.y-a['y'])*math.cos(heading)
        yaw_error=angle(math.radians(t.rotation.yaw)-heading)
        self.episode_ticks+=1
        if abs(signed)<=.15 and abs(yaw_error)<=math.radians(2):self.recovery_hold+=1
        else:self.recovery_hold=0
        if self.recovery_hold>=10 and self.recovered_at<0 and self.episode_ticks>=10:self.recovered_at=(self.episode_ticks-9)*self.args.dt
        goal=min(points,key=lambda q:abs(q['s']-self.case['goal_s']))
        dist=math.hypot(p.x-goal['x'],p.y-goal['y'])
        terminal=0
        if len(self.collisions):terminal=2
        elif abs(signed)>1.1 or abs(yaw_error)>math.radians(20):terminal=3
        elif s<self.previous_s-1.5 or s>self.previous_s+3:terminal=4
        elif s>=self.case['goal_s']-2 and dist<=2.5 and abs(signed)<=.3 and abs(yaw_error)<=math.radians(3) and self.recovered_at>=0:terminal=1
        self.previous_s=max(self.previous_s,s)
        r=dict(s=s,total=self.case['goal_s'],goal_distance=dist,heading_error=abs(yaw_error),cte=abs(signed),clearance=999.,terminal=terminal,
               signed_cte=signed,signed_heading=yaw_error,recovery_time=self.recovered_at)
        self.latest_metrics=r;return r
    def advance(self,values):
        if self.transport=='direct':return super().step(values)
        if self.mode=='collect':
            if values:raise ValueError('teacher STEP has no controls')
            submitted=self.teacher_control()
        else:submitted=bounded_control(values,self.previous_steer,self.args.dt)
        control=self.carla.VehicleControl(steer=submitted[0],throttle=submitted[1],brake=submitted[2])
        replies=self.client.apply_batch_sync([self.carla.command.ApplyVehicleControl(self.vehicle.id,control)],False)
        if any(r.error for r in replies):raise RuntimeError('control batch failed')
        self.previous_steer=submitted[0];self.applied_control=submitted
        return self.capture()
    def rollout(self,values):
        if self.mode!='collect':raise ValueError('DAgger is training-only')
        self.mode='infer'
        try:return self.advance(values)
        finally:self.mode='collect'

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--catalog',required=True)
    options,rest=p.parse_known_args();args=parse_args(rest)
    import carla
    env=None
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        env=RecoveryEnvironment(args,carla,json.loads(pathlib.Path(options.catalog).read_text()));env.activate()
        print('READY JFRECOVERY1 '+args.version,flush=True)
        for line in sys.stdin:
            parts=line.split()
            if parts[0]=='RESET_RECOVERY' and len(parts)==4:frame=env.reset_route(int(parts[1]),parts[2],parts[3])
            elif parts[0]=='STEP' and len(parts) in (1,4):frame=env.advance(tuple(float(x) for x in parts[1:]))
            elif parts==['LABEL']:
                if env.mode!='collect':raise ValueError('teacher LABEL prohibited in inference')
                print('LABEL '+' '.join(str(x) for x in env.teacher_control()),flush=True);continue
            elif parts[0]=='ROLL' and len(parts)==4:frame=env.rollout(tuple(float(x) for x in parts[1:]))
            elif parts==['CLOSE']:env.close();env=None;print('CLOSED',flush=True);break
            else:raise ValueError('invalid recovery command')
            emit_frame(frame,sys.stdout.buffer);r=env.latest_metrics
            print('RECOVERY '+' '.join(str(x) for x in (env.case['command'],r['s'],r['total'],r['goal_distance'],r['signed_cte'],r['signed_heading'],r['recovery_time'],r['terminal'],*env.applied_control)),flush=True)
    except Exception as exc:
        print('ERROR '+type(exc).__name__+' '+str(exc).replace('\n',' ')[:400],flush=True);return 1
    finally:
        if env is not None:env.close()
    return 0
if __name__=='__main__':raise SystemExit(main())
