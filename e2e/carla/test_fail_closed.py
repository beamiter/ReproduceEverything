"""Fault submission tests with explicit fake actors,not physical stopping proof."""
import queue,unittest
from types import SimpleNamespace
from sidecar import CarlaEnvironment

class FailClosedTests(unittest.TestCase):
    def environment(self):
        e=object.__new__(CarlaEnvironment);calls=[];e.vehicle=SimpleNamespace(id=7,apply_control=lambda _:None);e.carla=SimpleNamespace(VehicleControl=lambda **k:k,command=SimpleNamespace(ApplyVehicleControl=lambda ident,c:c));e.args=SimpleNamespace(dt=.05,timeout=.005);e.previous_steer=.1;e.mode='infer';e.inbox=queue.Queue();e.world=SimpleNamespace(tick=lambda _:10)
        def batch(commands,tick):self.assertFalse(tick);calls.extend(commands);return [SimpleNamespace(error='')]
        e.client=SimpleNamespace(apply_batch_sync=batch);return e,calls
    def test_missing_control_requests_full_brake_and_latches(self):
        e,calls=self.environment()
        with self.assertRaises(ValueError):e.step(None)
        self.assertEqual(calls,[dict(steer=0.,throttle=0.,brake=1.)]);self.assertEqual(e.applied_control,(0.,0.,1.))
        with self.assertRaisesRegex(RuntimeError,'latched'):e.step((0.,.2,0.))
        self.assertEqual(len(calls),1)
    def test_missing_camera_and_stale_only_queue_brake_before_returning_error(self):
        for stale in (False,True):
            e,calls=self.environment()
            if stale:e.inbox.put(SimpleNamespace(frame=9))
            with self.assertRaises(TimeoutError):e.capture()
            self.assertEqual(calls,[dict(steer=0.,throttle=0.,brake=1.)]);self.assertIsNotNone(e.input_fault)
    def test_future_frame_and_failed_brake_are_not_success(self):
        e,calls=self.environment();e.inbox.put(SimpleNamespace(frame=11))
        with self.assertRaises(RuntimeError):e.capture()
        self.assertEqual(len(calls),1)
        e.client.apply_batch_sync=lambda *_:[SimpleNamespace(error='fixture RPC rejection')];self.assertFalse(e.emergency_stop('fixture'));self.assertIsNotNone(e.input_fault)
    def test_sticky_direct_control_cache_cannot_suppress_repeated_brake_batches(self):
        e,calls=self.environment()
        def cached(_):raise AssertionError('direct actor API must not be used for emergency')
        e.vehicle.apply_control=cached
        self.assertTrue(e.emergency_stop('first'));self.assertTrue(e.emergency_stop('repeat'))
        self.assertEqual(calls,[dict(steer=0.,throttle=0.,brake=1.)]*2)

if __name__=='__main__':unittest.main()
