import unittest,random,queue,copy,tempfile,pathlib,io,json
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from sidecar import CarlaEnvironment,matching_frame
from camera_audit_sidecar import CameraAuditEnvironment,profile_overrides
from camera_metrics import planned_runs,pixel_difference,near_repeatability
from recovery_sidecar import RecoveryEnvironment
class CameraAuditTests(unittest.TestCase):
    def test_default_weather_recipe_and_rng_are_unchanged(self):
        initial=SimpleNamespace(cloudiness=60,precipitation=40,wetness=80,fog_density=5,sun_altitude_angle=20,sun_azimuth_angle=275,wind_intensity=30,precipitation_deposits=40)
        env=object.__new__(CarlaEnvironment);env.world=SimpleNamespace(get_weather=lambda:copy.deepcopy(initial));a=random.Random(420001);b=random.Random(420001)
        w=env.seeded_weather(a);expected=[b.uniform(0,35),b.uniform(45,80),b.uniform(0,360)]
        self.assertEqual([w.cloudiness,w.sun_altitude_angle,w.sun_azimuth_angle],expected);self.assertEqual(a.random(),b.random());self.assertEqual(w.wind_intensity,30);self.assertEqual(w.precipitation_deposits,40)
    def test_cloudless_still_consumes_same_rng_draws(self):
        initial=SimpleNamespace(cloudiness=60,precipitation=40,wetness=80,fog_density=5,sun_altitude_angle=20,sun_azimuth_angle=275)
        def env(profile):
            e=object.__new__(CameraAuditEnvironment);e.profile=profile;e.world=SimpleNamespace(get_weather=lambda:copy.deepcopy(initial));return e
        a=random.Random(1);b=random.Random(1);normal=env('baseline').seeded_weather(a);clear=env('cloudless').seeded_weather(b)
        self.assertEqual(clear.cloudiness,0);self.assertEqual(normal.sun_altitude_angle,clear.sun_altitude_angle);self.assertEqual(normal.sun_azimuth_angle,clear.sun_azimuth_angle);self.assertEqual(a.random(),b.random())
    def test_default_camera_only_sets_existing_four_values(self):
        bp=SimpleNamespace(values={},set_attribute=lambda k,v:bp.values.__setitem__(k,v));env=object.__new__(CarlaEnvironment);env.args=SimpleNamespace(width=64,height=40)
        self.assertIs(env.camera_blueprint(SimpleNamespace(find=lambda _:bp)),bp);self.assertEqual(bp.values,dict(image_size_x='64',image_size_y='40',fov='90',sensor_tick='0'))
    def test_gray_schedule_changes_one_declared_factor_per_edge(self):
        runs=planned_runs();self.assertEqual(len(runs),24);self.assertEqual(len({tuple(r.values()) for r in runs}),24)
        for at in range(0,24,4):
            for a,b in zip(runs[at:at+3],runs[at+1:at+4]):
                x=profile_overrides(a['profile']);y=profile_overrides(b['profile']);self.assertEqual(sum(x[k]!=y[k] for k in ['weather','camera']),1)
    def test_frame_audit_counts_stale_without_accepting_future(self):
        inbox=queue.Queue();inbox.put(SimpleNamespace(frame=1));expected=SimpleNamespace(frame=2);inbox.put(expected);stats={}
        self.assertIs(matching_frame(inbox,2,.1,stats),expected);self.assertEqual(stats,dict(stale_discarded=1))
        inbox.put(SimpleNamespace(frame=4))
        with self.assertRaises(RuntimeError):matching_frame(inbox,3,.1,{})
    def test_exact_and_near_are_not_interchangeable(self):
        image=np.zeros((40,64,3),np.uint8);other=image.copy();other[0,0]=1;diff=pixel_difference(image,other)
        self.assertGreater(diff['changed_pixel_fraction'],0);self.assertTrue(near_repeatability(diff,[0,0],[0,0]));self.assertFalse(near_repeatability(diff,[.006,0],[.006,0]))
        with self.assertRaises(ValueError):pixel_difference(image,other.astype(np.float32))
    def test_safety_event_time_is_separate_from_observation_frame(self):
        # Synthetic capture fixture only, not native simulation evidence.
        with tempfile.TemporaryDirectory() as folder:
            env=object.__new__(CameraAuditEnvironment);env.audit_root=pathlib.Path(folder);env.audit_log=io.StringIO();env.last_audit={};env.latest_metrics={'terminal':3};env.invasions=[9];env.collisions=[]
            frame=(10,1.,64,40,3.,0,1,(0.,0.,0.),bytes(7680))
            with patch.object(RecoveryEnvironment,'capture',return_value=frame):self.assertEqual(env.capture(),frame)
            env.invasions.append(11);saved=json.loads(env.audit_log.getvalue())
            self.assertEqual(saved['lane_invasion_event_frames'],[9]);self.assertEqual(saved['event_lists_observed_at_world_frame'],10);self.assertEqual(saved['collision_event_frames'],[])
if __name__=='__main__':unittest.main()
