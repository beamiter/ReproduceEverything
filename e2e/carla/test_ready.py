import copy
import math
import unittest
from types import SimpleNamespace
from ready_gate import ReadyGate, readiness_failures, landing_plan
from ready_sidecar import ReadyEnvironment,ReadyRetestEnvironment
from ready_experiment import calibration_catalog,pairs,float32_control
from directed_sidecar import DirectedEnvironment


class ReadyTests(unittest.TestCase):
    def fixture(self):
        return dict(speed=3.,s=2.5,signed_cte=.7,signed_heading=math.radians(-3),z=.1,pitch=0.,roll=0.,terminal=0),dict(probe_stage='early',probe_heading='negative',target_yaw_deg=-3.),dict(z=.1,pitch=0.,roll=0.)

    def test_original_state_and_full_pose_bounds(self):
        state,case,settled=self.fixture();self.assertEqual(readiness_failures(state,case,settled),[])
        for key,value in [('speed',1.66),('s',4.),('signed_cte',.91),('signed_heading',-.18),('z',.13),('pitch',.6),('roll',.6),('terminal',3)]:
            self.assertTrue(readiness_failures(dict(state,**{key:value}),case,settled),key)
        self.assertEqual(readiness_failures(dict(state,speed=float('nan')),case,settled),['nonfinite_state'])

    def test_only_three_free_measured_ticks_open_gate(self):
        gate=ReadyGate()
        for i in range(5):self.assertFalse(gate.observe(i,[],False))
        for i in range(2):self.assertFalse(gate.observe(i+5,[],True))
        self.assertTrue(gate.observe(7,[],True));gate.require_main(7)
        with self.assertRaises(ValueError):gate.observe(8,[],True)

    def test_failed_streak_does_not_refund_budget(self):
        gate=ReadyGate()
        for i in range(20):gate.observe(i,['speed'] if i%3==2 else [],True)
        self.assertEqual(gate.ticks,20);self.assertFalse(gate.ready)
        with self.assertRaises(ValueError):gate.observe(20,[],True)
        with self.assertRaises(ValueError):gate.require_main(20)

    def test_main_labels_and_steps_fail_closed_before_native_call(self):
        env=object.__new__(ReadyEnvironment);env.gate=ReadyGate();env.last_snapshot=type('Snapshot',(),{'frame':123})();env.main_steps=0
        with self.assertRaises(ValueError):env.teacher_step()
        with self.assertRaises(ValueError):env.teacher_info()
        with self.assertRaises(ValueError):env.advance(())
        with self.assertRaises(ValueError):env.rollout((0,0,0))
        self.assertEqual(env.main_steps,0)

    def test_reset_caps_remain_separate(self):
        self.assertEqual(DirectedEnvironment.MAX_RESETS,6);self.assertEqual(ReadyEnvironment.MAX_RESETS,4)
        self.assertEqual(ReadyRetestEnvironment.MAX_RESETS,12)
        env=object.__new__(ReadyEnvironment);env.reset_count=4
        with self.assertRaises(ValueError):env.reset_route(1,'x','collect')

    def test_reanchor_does_not_increase_speed_and_avoids_segment_end(self):
        points=[dict(s=0,x=0,y=0),dict(s=3,x=3,y=0),dict(s=6,x=3,y=3)]
        plan=landing_plan(points,2.5,.7,-3,2.9,.05)
        self.assertAlmostEqual(math.hypot(*plan['velocity'][:2]),2.9);self.assertEqual(plan['landing_s'],2.95)
        self.assertAlmostEqual(plan['x']+2.9*.2*math.cos(math.radians(-3)),2.95)
        self.assertAlmostEqual(plan['y']+2.9*.2*math.sin(math.radians(-3)),.7)
        self.assertAlmostEqual(math.hypot(*landing_plan(points,2.5,.7,-3,3.2,.05)['velocity'][:2]),3.)
        with self.assertRaises(ValueError):landing_plan(points,2.5,.7,-3,1.66,.05)

    def test_declared_progress_window_caps_left_segment_landing(self):
        points=[dict(s=3.29,x=0,y=0),dict(s=3.890288887,x=.6,y=0)]
        old=landing_plan(points,3.5,0.,0.,2.85,.05)
        self.assertGreater(old['landing_s'],3.8)
        fixed=landing_plan(points,3.5,0.,0.,2.85,.05,progress_bounds=(1.8,3.8))
        self.assertEqual(fixed['landing_s'],3.75)
        with self.assertRaises(ValueError):landing_plan(points,3.5,0.,0.,2.85,.05,progress_bounds=(1.8,3.0))

    def test_calibration_manifest_is_deterministic_no_old_perturbed_spawn(self):
        source={'cases':[dict(id='right_center',road=13,road_kind='right',points=[dict(s=0,x=0,y=0),dict(s=10,x=10,y=0)])]};before=copy.deepcopy(source)
        catalog=calibration_catalog(source);self.assertEqual(source,before);self.assertEqual(catalog,calibration_catalog(source));self.assertEqual(len(catalog['cases']),4)
        self.assertEqual({(c['probe_stage'],c['probe_heading']) for c in catalog['cases']},{('early','negative'),('early','nonnegative'),('late','negative'),('late','nonnegative')})
        self.assertTrue(all(c['initial_offset_m']==0 and c['initial_yaw_deg']==0 for c in catalog['cases']))

    def test_failed_ready_pair_never_passes_even_with_equal_states(self):
        source={'cases':[dict(id='right_center',road=13,road_kind='right')]};catalog=calibration_catalog(source);s,_,_=self.fixture()
        results=[dict(case=c['id'],ready=False,final=s) for c in catalog['cases']]
        reports=pairs(results,catalog,dict(speed=.15,cte=.06,heading_deg=1.5,pitch_roll_deg=.5,z=.02,progress=.25))
        self.assertEqual(len(reports),4);self.assertFalse(any(p['passed'] for p in reports))

    def test_control_precision_uses_exact_native_float32_not_state_tolerance(self):
        expected=float32_control([.075,.6,0.])
        self.assertEqual(expected[1],.6000000238418579)
        self.assertNotEqual(expected,[.075,.6,0.])
        self.assertNotEqual(float32_control([.075,.59,0.]),expected)

    def test_v2_budget_is_explicit_and_v1_default_is_unchanged(self):
        self.assertEqual(ReadyGate().max_ticks,20)
        gate=ReadyGate(32)
        for i in range(32):gate.observe(i,['speed'],True)
        with self.assertRaises(ValueError):gate.observe(33,[],True)
        with self.assertRaises(ValueError):ReadyGate(33)

    def test_center_task_has_its_own_stricter_geometry_and_footprint_gate(self):
        state,case,settled=self.fixture();case=dict(case,readiness_profile='center',target_yaw_deg=0.)
        centered=dict(state,signed_cte=0.,signed_heading=0.,footprint_lane_ok=True)
        self.assertEqual(readiness_failures(centered,case,settled),[])
        self.assertIn('whole_footprint_lane',readiness_failures(dict(centered,footprint_lane_ok=False),case,settled))
        self.assertIn('signed_cte',readiness_failures(dict(centered,signed_cte=.7),case,settled))
        _,oldcase,_=self.fixture();self.assertIn('signed_cte',readiness_failures(centered,oldcase,settled))

    def test_full_footprint_checks_all_corners_without_road_projection(self):
        env=object.__new__(ReadyEnvironment);vertices=[SimpleNamespace(x=x,y=y,z=z) for x in (-2,2) for y in (-1,1) for z in (-1,1)]
        env.vehicle=SimpleNamespace(bounding_box=SimpleNamespace(get_world_vertices=lambda _:vertices,extent=SimpleNamespace(x=2,y=1),location=SimpleNamespace(x=0,y=0,z=0)))
        calls=[]
        def waypoint(v,**kwargs):calls.append(kwargs);return SimpleNamespace(road_id=13,lane_id=1,lane_width=4.)
        world_map=SimpleNamespace(get_waypoint=waypoint);env.world=SimpleNamespace(get_map=lambda:world_map);env.carla=SimpleNamespace(Location=lambda **kw:SimpleNamespace(**kw),LaneType=SimpleNamespace(Driving=1));transform=SimpleNamespace(location=SimpleNamespace(x=0,y=0,z=0),rotation=SimpleNamespace(yaw=0))
        proof=env.map_footprint(transform,dict(road=13,lane=1));self.assertTrue(proof['inside_expected_lane']);self.assertEqual(len(calls),8);self.assertTrue(all(k['project_to_road'] is False for k in calls))
        world_map.get_waypoint=lambda v,**kw:None if v.y<0 else SimpleNamespace(road_id=13,lane_id=1,lane_width=4.)
        self.assertFalse(env.map_footprint(transform,dict(road=13,lane=1))['inside_expected_lane'])


if __name__=='__main__':unittest.main()
