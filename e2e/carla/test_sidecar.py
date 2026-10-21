"""Unit/codec tests only. These do NOT run or validate a CARLA server."""
import io
import ast
import inspect
import math
import queue
import unittest
from types import SimpleNamespace
from sidecar import bounded_control, matching_frame, emit_frame, CarlaEnvironment, parse_args


class SidecarTests(unittest.TestCase):
    def test_no_implicit_traffic_manager_registration_or_listener(self):
        # CARLA 0.9.16 constructs TM even for set_autopilot(False).
        tree=ast.parse(inspect.getsource(CarlaEnvironment))
        forbidden=[node.func.attr for node in ast.walk(tree)
                   if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                   and node.func.attr in ('get_trafficmanager','set_autopilot')]
        self.assertEqual(forbidden,[])

    def test_frame_alignment_drops_old(self):
        inbox = queue.Queue()
        inbox.put(SimpleNamespace(frame=9))
        expected = SimpleNamespace(frame=10)
        inbox.put(expected)
        self.assertIs(matching_frame(inbox,10,.1),expected)

    def test_future_frame_is_failure(self):
        inbox = queue.Queue()
        inbox.put(SimpleNamespace(frame=11))
        with self.assertRaises(RuntimeError):
            matching_frame(inbox,10,.1)

    def test_camera_timeout(self):
        with self.assertRaises(TimeoutError):
            matching_frame(queue.Queue(),10,.01)

    def test_actuator_limits(self):
        self.assertEqual(bounded_control((100,100,0),0,.05),(.07500000000000001,.6,0.))
        self.assertEqual(bounded_control((0,1,1),0,.05),(0.,0.,1.))
        for bad in ((math.nan,0,0),(0,math.inf,0),(0,0),()):
            with self.assertRaises(ValueError):
                bounded_control(bad,0,.05)

    def test_binary_rgb_wire_layout(self):
        buf = io.BytesIO()
        emit_frame((10,1.,2,1,3.,0,0,(0.,.3,0.),bytes([255,0,0,0,255,0])),buf)
        header,payload = buf.getvalue().split(b'\n',1)
        self.assertEqual(len(header.split()),12)
        self.assertEqual(payload,bytes([255,0,0,0,255,0]))

    def test_cleanup_owned_actors_even_after_sensor_stop_failure(self):
        calls=[]
        class Actor:
            type_id='sensor.camera.rgb'
            id=42
            def stop(self):
                calls.append('stop'); raise RuntimeError('injected stop failure')
            def destroy(self): calls.append('destroy'); return True
        env=object.__new__(CarlaEnvironment)
        env.actors=[Actor()]
        env.vehicle=None
        env.clear_episode()
        self.assertEqual(calls,['stop','destroy'])
        self.assertEqual(env.actors,[])

    def test_destroy_failure_is_not_falsely_acknowledged(self):
        actor=SimpleNamespace(type_id='vehicle.test',id=43,destroy=lambda:False)
        env=object.__new__(CarlaEnvironment);env.actors=[actor];env.vehicle=actor
        with self.assertRaisesRegex(RuntimeError,'cleanup unconfirmed'):
            env.clear_episode()
        self.assertEqual(env.actors,[actor])
        self.assertIs(env.vehicle,actor)

    def test_settings_restored_even_if_actor_cleanup_fails(self):
        calls=[]
        env=object.__new__(CarlaEnvironment)
        def failed(): raise RuntimeError('injected destroy failure')
        env.clear_episode=failed;env.tm=None;env.settings_changed=True
        env.weather_changed=True;env.original_weather='weather';env.original='settings'
        env.world=SimpleNamespace(set_weather=lambda x:calls.append(x),apply_settings=lambda x:calls.append(x))
        with self.assertRaisesRegex(RuntimeError,'injected destroy failure'):env.close()
        self.assertEqual(calls,['weather','settings'])
        self.assertFalse(env.weather_changed)
        self.assertFalse(env.settings_changed)

    def test_restore_settings_if_tm_cleanup_fails(self):
        calls=[]
        class TM:
            def set_synchronous_mode(self,value): raise RuntimeError('injected TM failure')
        env=object.__new__(CarlaEnvironment)
        env.clear_episode=lambda: calls.append('own actors only')
        env.tm=TM(); env.settings_changed=True; env.original='original settings'
        env.world=SimpleNamespace(apply_settings=lambda settings:calls.append(settings))
        with self.assertRaises(RuntimeError): env.close()
        self.assertEqual(calls,['own actors only','original settings'])
        self.assertFalse(env.settings_changed)

    def test_requires_exclusive_ownership_before_connecting(self):
        with self.assertRaises(ValueError):
            CarlaEnvironment(SimpleNamespace(exclusive=False),None)

    def test_invalid_configuration_rejected(self):
        for options in (['--dt','1'],['--lateral-jitter','0.6'],['--yaw-jitter','nan']):
            with self.subTest(options=options):
                with self.assertRaises(SystemExit): parse_args(options)

    def test_inference_does_not_call_geometry_teacher(self):
        calls=[]
        env=object.__new__(CarlaEnvironment)
        env.mode='infer';env.previous_steer=0.
        env.args=SimpleNamespace(dt=.05)
        env.carla=SimpleNamespace(VehicleControl=lambda **kw:kw)
        env.vehicle=SimpleNamespace(apply_control=lambda action:calls.append(action))
        env.capture=lambda:'actual capture boundary'
        def forbidden(): raise AssertionError('geometry teacher called in inference')
        env.teacher_control=forbidden
        self.assertEqual(env.step((.1,.2,0.)),'actual capture boundary')
        self.assertEqual(calls[0]['throttle'],.2)

    def test_submitted_control_labels_are_available_before_tick_capture(self):
        env=object.__new__(CarlaEnvironment)
        env.mode='collect';env.previous_steer=0.
        env.carla=SimpleNamespace(VehicleControl=lambda **kw:kw)
        sent=[]
        env.vehicle=SimpleNamespace(apply_control=sent.append)
        env.teacher_control=lambda:(.05,.4,0.)
        env.applied_control=(0.,0.,1.) # stale warmup control must not become label
        env.capture=lambda:env.applied_control
        self.assertEqual(env.step(()),(.05,.4,0.))
        self.assertEqual(sent,[dict(steer=.05,throttle=.4,brake=0.)])

    def test_collection_applies_teacher_before_capture(self):
        calls=[]
        env=object.__new__(CarlaEnvironment)
        env.mode='collect';env.previous_steer=0.
        env.carla=SimpleNamespace(VehicleControl=lambda **kw:kw)
        env.vehicle=SimpleNamespace(apply_control=lambda action:calls.append(action))
        env.teacher_control=lambda:(.1,.2,0.)
        env.capture=lambda:len(calls)
        self.assertEqual(env.step(()),1)
        with self.assertRaises(ValueError):env.step((0.,0.,0.))


if __name__=='__main__': unittest.main()
