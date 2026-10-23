#!/usr/bin/env python3
"""CARLA 0.9.16 stdio bridge. No simulator truth is included in policy inputs.

Dedicated, caller-owned CARLA server required. Never launches/reloads maps,
opens a Traffic Manager listener, or destroys unrelated actors.
"""
import argparse
import math
import queue
import random
import signal
import sys
import time


def matching_frame(inbox, expected, timeout, stats=None):
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"camera frame {expected} timed out")
        try:
            image = inbox.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError(f"camera frame {expected} timed out") from exc
        if image.frame < expected:
            if stats is not None:stats['stale_discarded']=stats.get('stale_discarded',0)+1
            continue
        if image.frame > expected:
            raise RuntimeError(f"camera/world frame mismatch: {image.frame} > {expected}")
        return image


def clipped_control(values):
    """Static actuator envelope, independent of controller history."""
    try:valid=len(values)==3 and all(math.isfinite(v) for v in values)
    except (TypeError,ValueError):valid=False
    if not valid:
        raise ValueError("control requires finite steer, throttle, brake")
    steer, throttle, brake = values
    steer = max(-0.7, min(0.7, steer))
    throttle, brake = max(0., min(.6, throttle)), max(0., min(1., brake))
    if brake > 0.:
        throttle = 0.
    return steer, throttle, brake


def bounded_control(values, previous, dt, steer_rate=1.5):
    if not all(math.isfinite(v) for v in (previous,dt,steer_rate)) or dt<=0 or steer_rate<0 or abs(previous)>.7:
        raise ValueError('invalid actuator history or rate limit')
    steer,throttle,brake=clipped_control(values)
    steer=max(previous-steer_rate*dt,min(previous+steer_rate*dt,steer))
    return steer,throttle,brake


class CarlaEnvironment:
    def __init__(self, args, carla):
        if not args.exclusive:
            raise ValueError("--exclusive requires a dedicated caller-owned CARLA server")
        self.args, self.carla = args, carla
        self.client = carla.Client(args.host, args.port)
        self.client.set_timeout(args.timeout)
        self.client_version = self.client.get_client_version()
        self.server_version = self.client.get_server_version()
        if self.client_version != args.version or self.server_version != args.version:
            raise RuntimeError(f"version mismatch: required={args.version}, client={self.client_version}, server={self.server_version}")
        self.world = self.client.get_world()
        self.original = self.world.get_settings()
        self.original_weather = self.world.get_weather()
        self.weather_changed = False
        self.actors, self.vehicle, self.tm = [], None, None
        self.settings_changed = False
        self.mode, self.previous_steer = 'infer', 0.
        self.applied_control = (0.,0.,1.)
        self.inbox = queue.Queue(maxsize=8)
        self.camera_queue_drops = 0
        self.collisions, self.invasions = [], []
        if self.original.synchronous_mode:
            raise RuntimeError("server already synchronous; refuse to take over another ticking client")
        if list(self.world.get_actors().filter('vehicle.*')) or list(self.world.get_actors().filter('sensor.*')):
            raise RuntimeError("server has existing vehicles/sensors; refuse to alter a shared world")
        if self.original.no_rendering_mode:
            raise RuntimeError("RGB requires rendering; no_rendering_mode is enabled")
        if args.expected_map and not self.world.get_map().name.endswith(args.expected_map):
            raise RuntimeError("server map differs from --expected-map; no automatic map reload")

    def activate(self):
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.args.dt
        settings.substepping = True
        settings.max_substep_delta_time = .01
        settings.max_substeps = 10
        self.settings_changed = True
        self.world.apply_settings(settings)

    def clear_episode(self):
        remaining=[]
        for actor in reversed(self.actors):
            try:
                if actor.type_id.startswith('sensor.'):
                    actor.stop()
            except Exception as exc:
                print(f"stop sensor {actor.id}: {exc}", file=sys.stderr)
            try:
                if actor.destroy() is not True:
                    raise RuntimeError('destroy did not confirm success')
            except Exception as exc:
                remaining.append(actor)
                print(f"cleanup actor {actor.id}: {exc}", file=sys.stderr)
        self.actors=list(reversed(remaining))
        if not any(actor is self.vehicle for actor in self.actors):
            self.vehicle=None
        self.inbox = queue.Queue(maxsize=8)
        self.camera_queue_drops = 0
        self.collisions, self.invasions = [], []
        if self.actors:
            raise RuntimeError('owned actor cleanup unconfirmed: '+','.join(str(actor.id) for actor in self.actors))

    def seeded_weather(self, rng):
        """Existing default weather recipe; hooks only specialize diagnostics."""
        weather=self.world.get_weather()
        weather.cloudiness=rng.uniform(0.,35.);weather.precipitation=0.;weather.wetness=0.;weather.fog_density=0.
        weather.sun_altitude_angle=rng.uniform(45.,80.);weather.sun_azimuth_angle=rng.uniform(0.,360.)
        return weather

    def camera_blueprint(self, library):
        camera_bp=library.find('sensor.camera.rgb')
        for key,value in [('image_size_x',self.args.width),('image_size_y',self.args.height),('fov',90),('sensor_tick',0)]:
            camera_bp.set_attribute(key,str(value))
        return camera_bp

    def on_camera_receive(self, image, sensor_id):
        pass

    def on_camera_capture(self, image, snapshot, stats):
        pass

    def reset(self, seed, spawn_index, mode, spawn_transform=None):
        self.input_fault = None
        if mode not in ('infer', 'collect'):
            raise ValueError("mode must be infer or collect")
        self.clear_episode()
        self.mode, self.previous_steer = mode, 0.
        # Scene seed affects only rendered environment, never the policy input.
        rng = random.Random(seed)
        weather = self.seeded_weather(rng)
        self.weather_changed = True
        self.world.set_weather(weather)
        points = self.world.get_map().get_spawn_points()
        if spawn_transform is None and not 0 <= spawn_index < len(points):
            raise ValueError(f"spawn index outside 0..{len(points)-1}")
        library = self.world.get_blueprint_library()
        vehicle_bp = library.find('vehicle.tesla.model3')
        spawn = points[spawn_index] if spawn_transform is None else spawn_transform
        # Optional, seeded recovery curriculum; simulator truth stays here.
        right = spawn.get_right_vector()
        lateral = rng.uniform(-self.args.lateral_jitter,self.args.lateral_jitter)
        yaw = rng.uniform(-self.args.yaw_jitter,self.args.yaw_jitter)
        pose = self.carla.Transform(
            self.carla.Location(x=spawn.location.x+lateral*right.x,
                                y=spawn.location.y+lateral*right.y,z=spawn.location.z),
            self.carla.Rotation(pitch=spawn.rotation.pitch,yaw=spawn.rotation.yaw+yaw,
                                roll=spawn.rotation.roll))
        self.vehicle = self.world.try_spawn_actor(vehicle_bp, pose)
        if self.vehicle is None:
            raise RuntimeError("spawn point is occupied")
        self.actors.append(self.vehicle)
        camera_bp = self.camera_blueprint(library)
        camera = self.world.spawn_actor(camera_bp, self.carla.Transform(self.carla.Location(x=1.5,z=1.6)), attach_to=self.vehicle)
        self.actors.append(camera)
        inbox = self.inbox
        def receive(image):
            self.on_camera_receive(image,camera.id)
            try:
                inbox.put_nowait(image)
            except queue.Full:
                self.camera_queue_drops += 1
                try:
                    inbox.get_nowait()
                except queue.Empty:
                    pass
                try:
                    inbox.put_nowait(image)
                except queue.Full:
                    pass
        camera.listen(receive)
        for name, events in [('sensor.other.collision',self.collisions),('sensor.other.lane_invasion',self.invasions)]:
            actor = self.world.spawn_actor(library.find(name), self.carla.Transform(), attach_to=self.vehicle)
            self.actors.append(actor)
            actor.listen(lambda event, target=events: target.append(event.frame))
        if mode == 'collect':
            wheels = self.vehicle.get_physics_control().wheels
            self.teacher_steer_angle = max(w.max_steer_angle for w in wheels) * math.pi / 180.
        # Freshly spawned vehicles are manually controlled and never registered
        # with TM. Even set_autopilot(False) constructs TM in CARLA 0.9.16 and
        # may open a host listener; do not invoke it for an unregistered actor.
        self.vehicle.apply_control(self.carla.VehicleControl(brake=1.))
        self.applied_control = (0.,0.,1.)
        # Fixed brake-held warmup lets the vehicle settle and the camera expose;
        # identical for all policies/ablations, never counted as driving success.
        for _ in range(4):
            self.capture()
        return self.capture()

    def teacher_control(self):
        """Training-only waypoint teacher. Inference must never call this."""
        location = self.vehicle.get_location()
        transform = self.vehicle.get_transform()
        velocity = self.vehicle.get_velocity()
        speed = math.sqrt(velocity.x**2+velocity.y**2+velocity.z**2)
        waypoint = self.world.get_map().get_waypoint(location, project_to_road=True,
                                                    lane_type=self.carla.LaneType.Driving)
        if waypoint is None:
            raise RuntimeError('teacher has no driving waypoint')
        lookahead = max(4.,speed)
        candidates = waypoint.next(lookahead)
        if not candidates:
            raise RuntimeError('teacher road ends')
        yaw = math.radians(transform.rotation.yaw)
        # Follow the least-turning continuation; this is not destination navigation.
        def error(wp):
            target = wp.transform.location
            angle = math.atan2(target.y-location.y,target.x-location.x)-yaw
            return math.atan2(math.sin(angle),math.cos(angle))
        target = min(candidates,key=lambda wp:abs(error(wp)))
        heading_error = error(target)
        steering = math.atan2(2*2.875*math.sin(heading_error),lookahead)/max(self.teacher_steer_angle,.1)
        drive = .5*(self.args.teacher_speed-speed)
        return bounded_control((steering,max(0.,drive),max(0.,-drive)),self.previous_steer,self.args.dt)

    def emergency_stop(self, reason):
        """Request full brake without advancing physics; not proof of stopping."""
        self.input_fault=str(reason)
        if getattr(self,'vehicle',None) is None:return False
        try:
            control=self.carla.VehicleControl(steer=0.,throttle=0.,brake=1.)
            # Vehicle.ApplyControl's sticky client cache is NOT updated by
            # apply_batch_sync. A warmup brake can otherwise suppress this
            # identical direct command after later batch throttle commands.
            replies=self.client.apply_batch_sync([self.carla.command.ApplyVehicleControl(self.vehicle.id,control)],False)
            if len(replies)!=1 or any(r.error for r in replies):return False
            self.previous_steer=0.;self.applied_control=(0.,0.,1.)
            return True
        except Exception:return False

    def capture(self):
        try:return self._capture_frame()
        except Exception:
            self.emergency_stop('camera_or_aligned_world_input_failed')
            raise

    def _capture_frame(self):
        started=time.monotonic()
        frame = self.world.tick(self.args.timeout)
        tick_returned=time.monotonic();stats={'stale_discarded':0}
        image = matching_frame(self.inbox, frame, self.args.timeout,stats)
        snapshot = self.world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError("another client advanced the world")
        self.last_snapshot = snapshot
        actor = snapshot.find(self.vehicle.id)
        if actor is None:raise RuntimeError("vehicle missing from aligned world snapshot")
        stats.update(tick_started=started,tick_returned=tick_returned,matched_at=time.monotonic(),queue_size=self.inbox.qsize(),queue_drops=self.camera_queue_drops)
        self.on_camera_capture(image,snapshot,stats)
        velocity = actor.get_velocity()
        speed = math.sqrt(velocity.x**2+velocity.y**2+velocity.z**2)
        import numpy as np
        bgra = np.frombuffer(image.raw_data,dtype=np.uint8).reshape(image.height,image.width,4)
        rgb = bgra[:,:,:3][:,:,::-1].copy().tobytes()
        # get_control() is a cached client value and was observed one frame late.
        # Supervise the bounded command submitted before THIS world tick.
        label = self.applied_control if self.mode == 'collect' else (0.,0.,0.)
        return (frame, image.timestamp, image.width, image.height, speed,
                sum(f <= frame for f in self.collisions),sum(f <= frame for f in self.invasions),label,rgb)

    def step(self, control):
        if getattr(self,'input_fault',None):raise RuntimeError('input fault latched;RESET required')
        if self.vehicle is None:
            raise RuntimeError("RESET is required")
        if self.mode == 'infer':
            try:
                steer,throttle,brake = bounded_control(control,self.previous_steer,self.args.dt)
            except ValueError:
                self.emergency_stop('invalid_or_missing_control')
                raise
            self.previous_steer = steer
            self.vehicle.apply_control(self.carla.VehicleControl(steer=steer,throttle=throttle,brake=brake))
        else:
            if control:
                raise ValueError("collection ticks do not accept policy actions")
            steer,throttle,brake = self.teacher_control()
            self.previous_steer = steer
            self.vehicle.apply_control(self.carla.VehicleControl(steer=steer,throttle=throttle,brake=brake))
        self.applied_control = (steer,throttle,brake)
        return self.capture()

    def close(self):
        try:
            self.emergency_stop('session_close')
            self.clear_episode()
            if self.tm is not None:
                self.tm.set_synchronous_mode(False)
        finally:
            try:
                if getattr(self,'weather_changed',False):
                    self.world.set_weather(self.original_weather)
                    self.weather_changed = False
            finally:
                if self.settings_changed:
                    self.world.apply_settings(self.original)
                    self.settings_changed = False


def emit_frame(result, stream):
    frame,timestamp,width,height,speed,collision,invasion,label,rgb = result
    header = f"FRAME {frame} {timestamp:.9f} {width} {height} {speed:.9f} {collision} {invasion} {label[0]:.9f} {label[1]:.9f} {label[2]:.9f} {len(rgb)}\n"
    stream.write(header.encode('ascii'))
    stream.write(rgb)
    stream.flush()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--port',type=int,default=2000)
    p.add_argument('--version',default='0.9.16')
    p.add_argument('--timeout',type=float,default=5.)
    p.add_argument('--dt',type=float,default=.05)
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--height',type=int,default=40)
    p.add_argument('--tm-port',type=int,default=8100)
    p.add_argument('--teacher-speed',type=float,default=4.5)
    p.add_argument('--lateral-jitter',type=float,default=0.)
    p.add_argument('--yaw-jitter',type=float,default=0.)
    p.add_argument('--expected-map',default='')
    p.add_argument('--exclusive',action='store_true')
    p.add_argument('--preflight',action='store_true')
    args = p.parse_args(argv)
    if not 0 < args.dt <= .1 or not 0 < args.timeout <= 30 or not 1 <= args.width <= 1920 or not 1 <= args.height <= 1080 or not 0 < args.teacher_speed <= 12 or not 0 <= args.lateral_jitter <= .5 or not 0 <= args.yaw_jitter <= 6:
        p.error('invalid time step, timeout or camera size')
    return args


def main(argv=None):
    args = parse_args(argv)
    import carla  # official wheel; no automatic install, no fallback simulator
    if args.preflight:
        client = carla.Client(args.host,args.port)
        client.set_timeout(args.timeout)
        version = client.get_server_version()
        print(f"client={client.get_client_version()} server={version}")
        return
    env = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    try:
        env = CarlaEnvironment(args,carla)
        env.activate()
        print('READY JFCARLA1 '+args.version,flush=True)
        for line in sys.stdin:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'RESET' and len(parts) == 4:
                result = env.reset(int(parts[1]),int(parts[2]),parts[3])
            elif parts[0] == 'STEP' and len(parts) in (1,4):
                result = env.step(tuple(float(x) for x in parts[1:]))
            elif parts == ['EMERGENCY_STOP']:
                if not env.emergency_stop('client_input_fault'):raise RuntimeError('brake submission unconfirmed')
                print('STOPPED',flush=True);continue
            elif parts[0] == 'CLOSE' and len(parts) == 1:
                env.close()
                env = None
                print('CLOSED',flush=True)
                break
            else:
                raise ValueError('invalid command')
            emit_frame(result,sys.stdout.buffer)
    except Exception as exc:
        message = str(exc).replace('\n',' ')[:400]
        print(f'ERROR {type(exc).__name__} {message}',flush=True)
        return 1
    finally:
        if env is not None:
            env.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
