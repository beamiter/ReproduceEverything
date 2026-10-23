"""State-only calibration: real camera/physics, bounded setup, fail-closed main gate."""
import json
import math
import random
import argparse
import pathlib
import signal
import sys
from directed_sidecar import DirectedEnvironment
from ready_gate import ReadyGate, readiness_failures, landing_plan, MAX_PREP_TICKS, ROLLIN_DEADLINE
from sidecar import bounded_control
from route_scenarios import project
from weather_contract import validate_weather_contract,apply_weather_contract


def control_values(control):
    return {key: getattr(control, key) for key in
            ('steer', 'throttle', 'brake', 'hand_brake', 'reverse', 'manual_gear_shift', 'gear')}


class ReadyEnvironment(DirectedEnvironment):
    MAX_RESETS = 4

    def __init__(self,args,carla,manifest,output,prep_ticks=20,rollin_deadline=16):
        if (prep_ticks,rollin_deadline) not in ((20,16),(32,28)):
            raise ValueError('only frozen v1/v2 time allocations supported')
        self.max_prep_ticks=prep_ticks
        self.rollin_deadline=rollin_deadline
        # Old frozen catalogs retain their historical partial recipe. New
        # controlled studies must opt into a fully specified versioned contract.
        self.weather_contract=None if 'weather_contract' not in manifest else validate_weather_contract(manifest['weather_contract'])
        super().__init__(args,carla,manifest,output)

    def seeded_weather(self, rng):
        if getattr(self,'weather_contract',None) is not None:
            return apply_weather_contract(self.world.get_weather(),self.weather_contract)
        return super().seeded_weather(random.Random(321012))

    def on_camera_capture(self, image, snapshot, stats):
        super().on_camera_capture(image, snapshot, stats)
        # CARLA getter is cached. This is separate from successful submission,
        # not relabelled as an instantaneous actuator acknowledgement.
        self.last_audit['native_control_readback'] = control_values(self.vehicle.get_control())
        self.last_audit['control_readback_semantics'] = 'cached last-tick getter; may lag submission'
        if self.case and self.case.get('readiness_profile')=='center':
            self.last_audit['initialization_footprint']=self.map_footprint(snapshot.find(self.vehicle.id).get_transform(),self.case)

    def measured_state(self, frame):
        transform = self.last_snapshot.find(self.vehicle.id).get_transform()
        state=dict(self.latest_metrics, speed=frame[4], z=transform.location.z,
                    pitch=transform.rotation.pitch, roll=transform.rotation.roll,
                    frame=frame[0], timestamp=frame[1])
        if self.case.get('readiness_profile')=='center':
            footprint=self.last_audit['initialization_footprint']
            state.update(footprint_lane_ok=footprint['inside_expected_lane'],footprint=footprint)
        return state

    def map_footprint(self,transform,case):
        # Initialization/evaluation only. These fields never reach RouteObservation.
        box=self.vehicle.bounding_box
        vertices=sorted(box.get_world_vertices(transform),key=lambda v:v.z)[:4]
        world_map=self.world.get_map();corners=[];sensor_corners=[]
        def query(v):
            wp=world_map.get_waypoint(v,project_to_road=False,lane_type=self.carla.LaneType.Driving)
            return dict(location=[v.x,v.y,v.z],road_id=None if wp is None else wp.road_id,lane_id=None if wp is None else wp.lane_id,lane_width=None if wp is None else wp.lane_width)
        for v in vertices:corners.append(query(v))
        # Match CARLA0.9.16 LaneInvasionSensor.cpp MakeBounds as a separate
        # diagnostic: yaw-only extent rotation, box.location added in world.
        yaw=math.radians(transform.rotation.yaw);c,s=math.cos(yaw),math.sin(yaw)
        for x,y in ((box.extent.x,box.extent.y),(-box.extent.x,box.extent.y),(box.extent.x,-box.extent.y),(-box.extent.x,-box.extent.y)):
            sensor_corners.append(query(self.carla.Location(x=transform.location.x+box.location.x+c*x-s*y,y=transform.location.y+box.location.y+s*x+c*y,z=transform.location.z+box.location.z)))
        return dict(corners=corners,sensor_corners=sensor_corners,expected_road=case['road'],expected_lane=case['lane'],
                    inside_expected_lane=all(c['road_id']==case['road'] and c['lane_id']==case['lane'] for c in corners+sensor_corners))

    def prep_step(self, frame, command, phase, manual):
        if self.gate.ticks >= self.max_prep_ticks:
            raise ValueError('preparation tick cap')
        before = control_values(self.vehicle.get_control())
        control = self.carla.VehicleControl(steer=command[0], throttle=command[1], brake=command[2],
                                           manual_gear_shift=manual, gear=1 if manual else 0)
        replies = self.client.apply_batch_sync([self.carla.command.ApplyVehicleControl(self.vehicle.id, control)], False)
        if any(r.error for r in replies):
            raise RuntimeError('preparation control submission failed')
        self.previous_steer = command[0]
        self.applied_control = command
        self.phase = 'prepare_' + phase
        self.action_index = self.gate.ticks + 1
        source = self.measured_state(frame)
        new_frame = self.capture()
        state = self.measured_state(new_frame)
        failures = readiness_failures(state, self.case, self.settled)
        self.gate.observe(new_frame[0], failures, free=phase == 'verify')
        row = dict(tick=self.gate.ticks, phase=phase, source=source, measured=state,
                   submitted=control_values(control), readback_before=before,
                   readback_after=control_values(self.vehicle.get_control()),
                   readback_semantics='cached; not authoritative label',
                   failures=failures, consecutive_ready=self.gate.streak, ready=self.gate.ready)
        with (self.audit_root/'preparation.jsonl').open('a') as stream:
            stream.write(json.dumps(row, sort_keys=True)+'\n')
        return new_frame

    def reset_route(self, seed, case_id, mode):
        self.gate = ReadyGate(getattr(self,'max_prep_ticks',MAX_PREP_TICKS))
        self.main_steps = 0
        # Catalog initial pose remains the original center start for roll-in;
        # target perturbations are applied explicitly once below, never hidden.
        frame = super().reset_route(seed, case_id, mode)
        self.settled = self.measured_state(frame)
        stable = 0
        while self.gate.ticks < self.rollin_deadline:
            command = self.teacher_control()
            frame = self.prep_step(frame, command, 'rollin', True)
            stable = stable + 1 if 2.75 <= frame[4] <= 3.25 else 0
            if self.latest_metrics['terminal'] or stable >= 2:
                break
        record = dict(driver='teacher; artificial setup, not autonomous recovery',
                      warmup_ticks=28, settled=self.settled, reanchor=None)
        if stable >= 2 and not self.latest_metrics['terminal']:
            plan = landing_plan(self.case['points'], self.case['probe_spawn_s'],
                                self.case['target_offset_m'], self.case['target_yaw_deg'], frame[4], self.args.dt,
                                ((1.8,3.8) if self.case['probe_stage']=='early' else (4.8,7.8)) if self.case.get('bounded_landing') else None)
            pose = self.carla.Transform(self.carla.Location(x=plan['x'], y=plan['y'], z=self.settled['z']),
                self.carla.Rotation(pitch=self.settled['pitch'], yaw=plan['yaw_deg'], roll=self.settled['roll']))
            record['reanchor'] = dict(plan, source_frame=frame[0], source_measured_speed=frame[4],
                                      commands=['set_transform', 'set_target_velocity', 'set_target_angular_velocity0'])
            self.vehicle.set_transform(pose)
            self.vehicle.set_target_velocity(self.carla.Vector3D(*plan['velocity']))
            self.vehicle.set_target_angular_velocity(self.carla.Vector3D(0., 0., 0.))
            self.previous_s = project(self.case['points'], plan['x'], plan['y'], 0.)[1]
            self.recovery_hold = 0
            self.recovered_at = -1.
            drive = .7*(3.-frame[4])
            command = bounded_control((0., max(drive, 0.), max(-drive, 0.)), self.previous_steer, self.args.dt)
            frame = self.prep_step(frame, command, 'anchor', True)
            while self.gate.ticks < self.max_prep_ticks and not self.gate.ready:
                if self.latest_metrics['terminal']:
                    break
                frame = self.prep_step(frame, self.teacher_control(), 'verify', False)
        reason = 'ready' if self.gate.ready else ('rollin_speed_deadline' if stable < 2 else 'measured_state_timeout_or_terminal')
        record.update(ready=self.gate.ready, reason=reason, preparation_ticks=self.gate.ticks,
                      ready_streak=self.gate.streak, last_failures=self.gate.last_failures,
                      final=self.measured_state(frame), ready_frame=self.gate.frame, main_steps=0,
                      policy_forwards=0, model_loaded=False)
        self.preparation_result = record
        (self.audit_root/'ready.json').write_text(json.dumps(record, indent=2, sort_keys=True)+'\n')
        return frame

    def teacher_info(self, previous_override=None):
        self.gate.require_main(self.last_snapshot.frame)
        return super().teacher_info(previous_override)

    def advance(self, values):
        self.gate.require_main(self.last_snapshot.frame)
        if values:
            raise ValueError('only teacher main actions are accepted')
        return super().advance(values)

    def teacher_step(self):
        self.gate.require_main(self.last_snapshot.frame)
        if self.main_steps >= 100:
            raise ValueError('100 main teacher step cap')
        self.phase = 'control'
        self.main_steps += 1
        self.action_index = self.main_steps
        return self.advance(())

    def rollout(self, values):
        raise ValueError('readiness diagnostic never accepts policy controls')


class ReadyRetestEnvironment(ReadyEnvironment):
    MAX_RESETS=12


def main():
    from sidecar import parse_args,emit_frame
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--catalog',required=True);p.add_argument('--audit-output',required=True);opts,rest=p.parse_known_args();args=parse_args(rest)
    import carla
    env=None;signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        env=ReadyRetestEnvironment(args,carla,json.loads(pathlib.Path(opts.catalog).read_text()),opts.audit_output,prep_ticks=32,rollin_deadline=28)
        env.activate();print('READY JFRECOVERY1 '+args.version,flush=True)
        for line in sys.stdin:
            parts=line.split()
            if parts[:1]==['RESET_RECOVERY'] and len(parts)==4:frame=env.reset_route(int(parts[1]),parts[2],parts[3])
            elif parts==['PREP_STATUS']:
                print(f'PREPSTATUS {int(env.gate.ready)} {env.gate.ticks} {env.last_snapshot.frame}',flush=True);continue
            elif parts==['LABEL_INFO']:
                print('LABELINFO '+' '.join(str(x) for x in env.teacher_info()),flush=True);continue
            elif parts==['STEP']:frame=env.teacher_step()
            elif parts==['CLOSE']:env.close();env=None;print('CLOSED',flush=True);break
            else:raise ValueError('ready retest only accepts reset,status,currentlabel,teacherSTEP,close')
            emit_frame(frame,sys.stdout.buffer);r=env.latest_metrics
            print('RECOVERY '+' '.join(str(x) for x in (env.case['command'],r['s'],r['total'],r['goal_distance'],r['signed_cte'],r['signed_heading'],r['recovery_time'],r['terminal'],*env.applied_control)),flush=True)
    finally:
        if env is not None:env.close()


if __name__=='__main__':main()
