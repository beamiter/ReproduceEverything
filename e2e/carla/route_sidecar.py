#!/usr/bin/env python3
"""Route setup/teacher/evaluator. Policy receives only RGB, speed, discrete intent."""
import argparse,json,math,pathlib,signal,sys
from sidecar import CarlaEnvironment,parse_args,emit_frame,bounded_control
from route_scenarios import project,score,angle


class RouteEnvironment(CarlaEnvironment):
    def __init__(self,args,carla,manifest):
        super().__init__(args,carla)
        if self.world.get_map().name.split('/')[-1]!=manifest['map']:raise ValueError('route manifest map mismatch')
        self.cases={c['id']:c for c in manifest['cases']}
        self.case=None;self.previous_s=0.;self.obstacle=None;self.hold=0

    def route_spawn_point(self,case):
        """Default unchanged; diagnostics may explicitly initialize along the route."""
        return case['points'][0]

    def reset_route(self,seed,case_id,mode):
        case=self.cases[case_id];self.clear_episode()
        self.case=case;self.previous_s=0.;self.obstacle=None;self.hold=0
        p=self.route_spawn_point(case)
        offset=float(case.get('initial_offset_m',0.));yaw_offset=float(case.get('initial_yaw_deg',0.))
        if not math.isfinite(offset) or abs(offset)>.8 or not math.isfinite(yaw_offset) or abs(yaw_offset)>6:raise ValueError('invalid explicit initial perturbation')
        heading=math.radians(p['yaw'])
        pose=self.carla.Transform(self.carla.Location(x=p['x']-offset*math.sin(heading),y=p['y']+offset*math.cos(heading),z=p['z']+.5),self.carla.Rotation(yaw=p['yaw']+yaw_offset))
        frame=super().reset(seed,0,mode,spawn_transform=pose)
        # Brake-held settling is identical for every policy/intervention.
        for _ in range(10):frame=self.capture()
        if case['kind']=='blocked':
            p=min(case['points'],key=lambda x:abs(x['s']-case['obstacle_s']))
            pose=self.carla.Transform(self.carla.Location(x=p['x'],y=p['y'],z=p['z']+.5),self.carla.Rotation(yaw=p['yaw']))
            self.obstacle=self.world.try_spawn_actor(self.world.get_blueprint_library().find('vehicle.tesla.model3'),pose)
            if self.obstacle is None:raise RuntimeError('static obstacle spawn failed')
            self.actors.append(self.obstacle)
            self.obstacle.apply_control(self.carla.VehicleControl(hand_brake=True))
        for _ in range(12):frame=self.capture()
        if self.obstacle is not None:self.obstacle.set_simulate_physics(False)
        frame=self.capture()
        return frame

    def metrics(self,speed):
        actor=self.last_snapshot.find(self.vehicle.id)
        t=actor.get_transform();p=t.location;clearance=999.
        if self.obstacle is not None:
            q=self.last_snapshot.find(self.obstacle.id).get_transform().location
            clearance=math.hypot(p.x-q.x,p.y-q.y)-self.vehicle.bounding_box.extent.x-self.obstacle.bounding_box.extent.x
        r=score(self.case['points'],p.x,p.y,math.radians(t.rotation.yaw),speed,self.previous_s,
                self.case['goal_s'],self.case['kind']=='blocked',clearance,len(self.collisions))
        self.previous_s=max(self.previous_s,r['s'])
        if self.case['kind']=='blocked' and r['terminal']==1:
            self.hold+=1
            if self.hold<10:r['terminal']=0
        else:self.hold=0
        self.latest_metrics=r
        return r

    def capture(self):
        frame=super().capture()
        v=self.last_snapshot.find(self.vehicle.id).get_velocity()
        frame=frame[:4]+(math.hypot(v.x,v.y),)+frame[5:]
        if self.case is not None:self.metrics(frame[4])
        return frame

    def teacher_desired_control(self):
        r=self.latest_metrics;actor=self.last_snapshot.find(self.vehicle.id);t=actor.get_transform()
        p=t.location;yaw=math.radians(t.rotation.yaw)
        velocity=actor.get_velocity();speed=math.hypot(velocity.x,velocity.y)
        lookahead=max(3.,speed)
        target=min(self.case['points'],key=lambda x:abs(x['s']-min(r['s']+lookahead,self.case['points'][-1]['s'])))
        error=angle(math.atan2(target['y']-p.y,target['x']-p.x)-yaw)
        steer=math.atan2(2*2.875*math.sin(error),lookahead)/max(self.teacher_steer_angle,.1)
        desired=3.
        if self.case['kind']=='blocked':
            remaining=self.case['goal_s']-r['s']
            desired=min(desired,math.sqrt(max(0.,2*1.5*(remaining-.4))))
        drive=.7*(desired-speed)
        if self.case['kind']=='blocked' and self.case['goal_s']-r['s']<.5:drive=-1.
        return steer,max(drive,0.),max(-drive,0.)

    def teacher_control(self):
        return bounded_control(self.teacher_desired_control(),self.previous_steer,self.args.dt)


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--catalog',required=True)
    options,rest=p.parse_known_args();args=parse_args(rest)
    import carla
    manifest=json.loads(pathlib.Path(options.catalog).read_text());env=None
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        env=RouteEnvironment(args,carla,manifest);env.activate()
        print('READY JFROUTE1 '+args.version,flush=True)
        for line in sys.stdin:
            parts=line.split()
            if parts[0]=='ROUTE_RESET' and len(parts)==4:
                result=env.reset_route(int(parts[1]),parts[2],parts[3])
            elif parts[0]=='STEP' and len(parts) in (1,4):
                result=env.step(tuple(float(x) for x in parts[1:]))
            elif parts==['CLOSE']:
                env.close();env=None;print('CLOSED',flush=True);break
            else:raise ValueError('invalid route command')
            emit_frame(result,sys.stdout.buffer)
            r=env.latest_metrics
            print('ROUTE '+ ' '.join(str(x) for x in (env.case['command'],r['s'],r['total'],r['goal_distance'],r['heading_error'],r['cte'],r['clearance'],r['terminal'])),flush=True)
    except Exception as exc:
        print('ERROR '+type(exc).__name__+' '+str(exc).replace('\n',' ')[:400],flush=True);return 1
    finally:
        if env is not None:env.close()
    return 0


if __name__=='__main__':raise SystemExit(main())
