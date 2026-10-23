#!/usr/bin/env python3
"""Diagnostic camera profiles and raw telemetry; production camera defaults stay unchanged."""
import argparse,json,pathlib,signal,sys,time,hashlib,math,collections
from sidecar import parse_args,emit_frame
from recovery_sidecar import RecoveryEnvironment
from camera_probe import weather_values,blueprint_values
PROFILES=('baseline','cloudless','no_postprocess','cloudless_no_postprocess')
def profile_overrides(profile):
    if profile not in PROFILES:raise ValueError('unknown camera diagnostic profile')
    return dict(weather={'cloudiness':0.} if profile in ('cloudless','cloudless_no_postprocess') else {},
                camera={'enable_postprocess_effects':'false'} if profile in ('no_postprocess','cloudless_no_postprocess') else {})
def pose(t):
    return dict(location=[t.location.x,t.location.y,t.location.z],rotation_deg=[t.rotation.pitch,t.rotation.yaw,t.rotation.roll],matrix=t.get_matrix())
def vector(v):return [v.x,v.y,v.z]
def settings_values(s):
    return {n:getattr(s,n) for n in dir(s) if not n.startswith('_') and (getattr(s,n) is None or isinstance(getattr(s,n),(int,float,str,bool)))}
class CameraAuditEnvironment(RecoveryEnvironment):
    def __init__(self,args,carla,manifest,profile,output):
        if profile not in PROFILES:raise ValueError('unknown diagnostic profile')
        self.profile=profile;self.audit_root=pathlib.Path(output);self.audit_root.mkdir(parents=True,exist_ok=False)
        self.receipts={};self.capture_index=0;self.phase='warmup';self.action_index=0;self.last_audit=None;self.episode_info_saved=False
        self.audit_log=(self.audit_root/'frames.jsonl').open('w')
        super().__init__(args,carla,manifest)
    def seeded_weather(self,rng):
        weather=super().seeded_weather(rng)
        for key,value in profile_overrides(self.profile)['weather'].items():setattr(weather,key,value)
        return weather
    def camera_blueprint(self,library):
        bp=super().camera_blueprint(library)
        for key,value in profile_overrides(self.profile)['camera'].items():
            if not bp.has_attribute(key) or not bp.get_attribute(key).is_modifiable:raise RuntimeError('installed RGB blueprint lacks modifiable postprocess switch')
            bp.set_attribute(key,value)
        self.requested_camera=blueprint_values(bp,self.carla)
        return bp
    def on_camera_receive(self,image,sensor_id):
        self.receipts[image.frame]=dict(sensor_id=sensor_id,arrival_monotonic=time.monotonic())
    def on_camera_capture(self,image,snapshot,stats):
        if image.frame!=snapshot.frame or abs(image.timestamp-snapshot.timestamp.elapsed_seconds)>1e-6:raise RuntimeError('sensor/world frame or timestamp mismatch')
        cameras=[a for a in self.actors if a.type_id=='sensor.camera.rgb']
        if len(cameras)!=1:raise RuntimeError('one owned RGB sensor required')
        camera=cameras[0];receipt=self.receipts.pop(image.frame,None)
        if receipt is None or receipt['sensor_id']!=camera.id:raise RuntimeError('sensor receipt identity mismatch')
        body=snapshot.find(self.vehicle.id);sensor=snapshot.find(camera.id)
        raw=bytes(image.raw_data)
        if image.width!=64 or image.height!=40 or len(raw)!=64*40*4:raise RuntimeError('native BGRA dimensions mismatch')
        name=f'frame{image.frame:08d}';(self.audit_root/(name+'.bgra')).write_bytes(raw)
        self.capture_index+=1
        actors=list(self.world.get_actors());external=[a for a in actors if a.id!=self.vehicle.id and (a.type_id.startswith('vehicle.') or a.type_id.startswith('walker.'))]
        d=dict(frame=image.frame,image_timestamp=image.timestamp,world_frame=snapshot.frame,world_elapsed=snapshot.timestamp.elapsed_seconds,
            world_delta=snapshot.timestamp.delta_seconds,platform_timestamp=snapshot.timestamp.platform_timestamp,phase=self.phase,action_index=self.action_index,capture_index=self.capture_index,
            sensor_id=camera.id,vehicle_id=self.vehicle.id,width=image.width,height=image.height,fov=image.fov,raw_file=name+'.bgra',raw_bgra_sha256=hashlib.sha256(raw).hexdigest(),
            vehicle_pose=pose(body.get_transform()),vehicle_velocity=vector(body.get_velocity()),vehicle_angular_velocity=vector(body.get_angular_velocity()),vehicle_acceleration=vector(body.get_acceleration()),
            measurement_camera_pose=pose(image.transform),camera_rpc_pose=pose(camera.get_transform()),camera_snapshot_pose=None if sensor is None else pose(sensor.get_transform()),
            nominal_mount=pose(self.carla.Transform(self.carla.Location(x=1.5,z=1.6))),weather=weather_values(self.world.get_weather()),world_settings=settings_values(self.world.get_settings()),
            external_dynamic_actors=[dict(id=a.id,type_id=a.type_id,pose=pose(a.get_transform())) for a in external],actor_types=dict(collections.Counter(a.type_id for a in actors)),
            spectator_pose=pose(self.world.get_spectator().get_transform()),
            applied_before_capture=list(self.applied_control),queue=dict(stats,**receipt))
        if self.world.get_snapshot().frame!=snapshot.frame:raise RuntimeError('world advanced during camera telemetry query')
        self.last_audit=d
        if not self.episode_info_saved:
            physics=self.vehicle.get_physics_control()
            lights=[a for a in actors if a.type_id=='traffic.traffic_light']
            box=self.vehicle.bounding_box
            info=dict(profile=self.profile,weather_contract=getattr(self,'weather_contract',None),requested_camera=self.requested_camera,actor_camera_attributes=dict(camera.attributes),vehicle_attributes=dict(self.vehicle.attributes),
                vehicle_bounding_box=dict(location=vector(box.location),extent=vector(box.extent),rotation_deg=[box.rotation.pitch,box.rotation.yaw,box.rotation.roll]),
                vehicle_physics=dict(mass=physics.mass,drag_coefficient=physics.drag_coefficient,center_of_mass=vector(physics.center_of_mass),
                    steering_curve=[[v.x,v.y] for v in physics.steering_curve],wheels=[dict(position=vector(w.position),tire_friction=w.tire_friction,max_steer_angle=w.max_steer_angle,radius=w.radius) for w in physics.wheels]),
                initial_weather=weather_values(self.original_weather),effective_weather=d['weather'],world_settings=d['world_settings'],
                traffic_lights=[dict(id=a.id,state=str(a.get_state()),frozen=a.is_frozen()) for a in lights],map=self.world.get_map().name,
                version=self.server_version,render_history='absolute world/platform time recorded; engine exposure/sky/foliage internal state unavailable')
            (self.audit_root/'episode.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n');self.episode_info_saved=True
    def capture(self):
        frame=super().capture();d=self.last_audit;name=f'frame{frame[0]:08d}'
        (self.audit_root/(name+'.rgb')).write_bytes(frame[-1]);d.update(rgb_file=name+'.rgb',decoded_rgb_sha256=hashlib.sha256(frame[-1]).hexdigest(),ground_speed=frame[4],route=dict(self.latest_metrics),
            collision_event_frames=list(self.collisions),lane_invasion_event_frames=list(self.invasions),event_lists_observed_at_world_frame=frame[0])
        self.audit_log.write(json.dumps(d,sort_keys=True)+'\n');self.audit_log.flush()
        return frame
    def close(self):
        try:super().close()
        finally:
            self.audit_log.close()
            (self.audit_root/'cleanup.json').write_text(json.dumps(dict(actors_remaining=len(self.actors),settings_restored=not self.settings_changed,weather_restored=not self.weather_changed),indent=2)+'\n')
def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--catalog',required=True);p.add_argument('--camera-profile',choices=PROFILES,required=True);p.add_argument('--audit-output',required=True)
    opts,rest=p.parse_known_args();args=parse_args(rest);import carla
    env=None;signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        env=CameraAuditEnvironment(args,carla,json.loads(pathlib.Path(opts.catalog).read_text()),opts.camera_profile,opts.audit_output);env.activate();print('READY JFRECOVERY1 '+args.version,flush=True)
        for line in sys.stdin:
            parts=line.split()
            if parts[:1]==['RESET_RECOVERY'] and len(parts)==4 and parts[3]=='infer':frame=env.reset_route(int(parts[1]),parts[2],'infer')
            elif parts[:1]==['STEP'] and len(parts)==4:
                env.phase='control';env.action_index+=1;frame=env.advance(tuple(float(x) for x in parts[1:]))
            elif parts==['CLOSE']:env.close();env=None;print('CLOSED',flush=True);break
            else:raise ValueError('camera diagnostic supports inference RESET/STEP/CLOSE only')
            emit_frame(frame,sys.stdout.buffer);r=env.latest_metrics
            print('RECOVERY '+' '.join(str(x) for x in (env.case['command'],r['s'],r['total'],r['goal_distance'],r['signed_cte'],r['signed_heading'],r['recovery_time'],r['terminal'],*env.applied_control)),flush=True)
    except Exception as exc:
        print('ERROR '+type(exc).__name__+' '+str(exc).replace('\n',' ')[:400],flush=True);return 1
    finally:
        if env is not None:env.close()
    return 0
if __name__=='__main__':raise SystemExit(main())
