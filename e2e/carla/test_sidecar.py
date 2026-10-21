"""Unit/codec tests only. These do NOT run or validate a CARLA server."""
import io
import math
import queue
import unittest
from types import SimpleNamespace
from sidecar import bounded_control, matching_frame, emit_frame, CarlaEnvironment, parse_args


class SidecarTests(unittest.TestCase):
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
            def destroy(self): calls.append('destroy')
        env=object.__new__(CarlaEnvironment)
        env.actors=[Actor()]
        env.vehicle=None
        env.clear_episode()
        self.assertEqual(calls,['stop','destroy'])
        self.assertEqual(env.actors,[])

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
        with self.assertRaises(SystemExit): parse_args(['--dt','1'])


if __name__=='__main__': unittest.main()
