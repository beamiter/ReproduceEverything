#!/usr/bin/env python3
"""Single-road recovery transport. Truth is evaluator/teacher data, never model input."""
import argparse,json,math,pathlib,signal,sys
from sidecar import parse_args,emit_frame,bounded_control,clipped_control
from route_sidecar import RouteEnvironment
from route_scenarios import project,angle

def rear_reference_offset(curvature,rear_offset=1.4):
    """Inward rear-path offset for a body-center circular reference (geometry only)."""
    value=rear_offset*curvature
    if not math.isfinite(value) or abs(value)>=1:raise ValueError('unsupported curvature for rear reference')
    return rear_offset*rear_offset*curvature/(1+math.sqrt(1-value*value))

class RecoveryEnvironment(RouteEnvironment):
    def __init__(self,args,carla,manifest):
        super().__init__(args,carla,manifest)
        self.recovery_hold=0;self.recovered_at=-1.;self.episode_ticks=0
        self.evaluation=manifest.get('evaluation',{})
        allowed={'recovery_cte_m','recovery_heading_deg','goal_cte_m','goal_heading_deg','goal_margin_m','goal_radius_m','fail_on_lane_invasion'}
        if set(self.evaluation)-allowed or any((not isinstance(v,bool)) if k=='fail_on_lane_invasion' else (not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0) for k,v in self.evaluation.items()):raise ValueError('invalid evaluation limits')
        self.teacher_mode=manifest.get('teacher','base')
        self.teacher_gain=float(manifest.get('teacher_gain',1.))
        if not math.isfinite(self.teacher_gain) or not .5<=self.teacher_gain<=2:raise ValueError('invalid teacher calibration gain')
        if self.teacher_mode not in ('base','rear_axle_pursuit'):raise ValueError('invalid teacher mode')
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
        if abs(signed)<=self.evaluation.get('recovery_cte_m',.15) and abs(yaw_error)<=math.radians(self.evaluation.get('recovery_heading_deg',2)):self.recovery_hold+=1
        else:self.recovery_hold=0
        if self.recovery_hold>=10 and self.recovered_at<0 and self.episode_ticks>=10:self.recovered_at=(self.episode_ticks-9)*self.args.dt
        goal=min(points,key=lambda q:abs(q['s']-self.case['goal_s']))
        dist=math.hypot(p.x-goal['x'],p.y-goal['y'])
        terminal=0
        if len(self.collisions):terminal=2
        elif abs(signed)>1.1 or abs(yaw_error)>math.radians(20) or (self.evaluation.get('fail_on_lane_invasion',False) and self.invasions):terminal=3
        elif s<self.previous_s-1.5 or s>self.previous_s+3:terminal=4
        elif s>=self.case['goal_s']-self.evaluation.get('goal_margin_m',2) and dist<=self.evaluation.get('goal_radius_m',2.5) and abs(signed)<=self.evaluation.get('goal_cte_m',.3) and abs(yaw_error)<=math.radians(self.evaluation.get('goal_heading_deg',3)) and self.recovered_at>=0:terminal=1
        self.previous_s=max(self.previous_s,s)
        r=dict(s=s,total=self.case['goal_s'],goal_distance=dist,heading_error=abs(yaw_error),cte=abs(signed),clearance=999.,terminal=terminal,
               signed_cte=signed,signed_heading=yaw_error,recovery_time=self.recovered_at)
        self.latest_metrics=r;return r
    def teacher_desired_control(self):
        if self.teacher_mode=='base':return super().teacher_desired_control()
        actor=self.last_snapshot.find(self.vehicle.id);t=actor.get_transform();yaw=math.radians(t.rotation.yaw)
        rear_x=t.location.x-1.4*math.cos(yaw);rear_y=t.location.y-1.4*math.sin(yaw)
        _,rear_s,_=project(self.case['points'],rear_x,rear_y,self.previous_s)
        v=actor.get_velocity();speed=math.hypot(v.x,v.y);lookahead=max(3.5,1.2*speed)
        points=self.case['points'];index=min(range(len(points)),key=lambda i:abs(points[i]['s']-min(rear_s+lookahead,points[-1]['s'])))
        target=points[index];a=points[max(0,index-2)];b=points[min(len(points)-1,index+2)]
        curvature=angle(math.radians(b['yaw']-a['yaw']))/max(b['s']-a['s'],.1)
        offset=rear_reference_offset(curvature);target_yaw=math.radians(target['yaw'])
        dx=target['x']-offset*math.sin(target_yaw)-rear_x
        dy=target['y']+offset*math.cos(target_yaw)-rear_y
        error=angle(math.atan2(dy,dx)-yaw);actual_distance=max(math.hypot(dx,dy),.5)
        steer=math.atan2(2*2.875*math.sin(error),actual_distance)/max(self.teacher_steer_angle,.1)
        drive=.7*(3.-speed)
        return self.teacher_gain*steer,max(drive,0.),max(-drive,0.)

    def teacher_info(self,previous_override=None):
        if self.mode!='collect':raise ValueError('teacher information prohibited in inference')
        used=self.previous_steer if previous_override is None else previous_override
        if not math.isfinite(used) or abs(used)>.7:raise ValueError('invalid virtual control history')
        frame=self.world.get_snapshot().frame
        if frame!=self.last_snapshot.frame:raise RuntimeError('world advanced during teacher query')
        raw=self.teacher_desired_control();desired=clipped_control(raw)
        recommended=bounded_control(raw,used,self.args.dt)
        return (*raw,*desired,*recommended,used,self.previous_steer,*self.applied_control,frame,self.previous_s)

    def advance(self,values):
        if getattr(self,'input_fault',None):raise RuntimeError('input fault latched;RESET required')
        if self.transport=='direct':return super().step(values)
        if self.mode=='collect':
            if values:raise ValueError('teacher STEP has no controls')
            submitted=self.teacher_control()
        else:
            try:submitted=bounded_control(values,self.previous_steer,self.args.dt)
            except ValueError:
                self.emergency_stop('invalid_or_missing_control');raise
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
            elif parts[0]=='LABEL_INFO' and len(parts) in (1,2):
                info=env.teacher_info(None if len(parts)==1 else float(parts[1]))
                print('LABELINFO '+' '.join(str(x) for x in info),flush=True);continue
            elif parts[0]=='ROLL' and len(parts)==4:frame=env.rollout(tuple(float(x) for x in parts[1:]))
            elif parts==['EMERGENCY_STOP']:
                if not env.emergency_stop('client_input_fault'):raise RuntimeError('brake submission unconfirmed')
                print('STOPPED',flush=True);continue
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
