import copy,math,random,unittest
from unittest.mock import patch
from state_probe_experiment import probe_catalog
from state_probe_sidecar import probe_point,StateProbeEnvironment
from directed_sidecar import DirectedEnvironment
from route_sidecar import RouteEnvironment
from analyze_state_probe import state_hit,longest_run,decision
class StateProbeTests(unittest.TestCase):
    def test_factorial_is_deterministic_and_preserves_original_route(self):
        source={'cases':[dict(id='right_center',road=13,road_kind='right',points=[dict(s=0,x=0,y=0,z=0,yaw=0),dict(s=10,x=10,y=0,z=0,yaw=0)])]};before=copy.deepcopy(source);a=probe_catalog(source)
        self.assertEqual(a,probe_catalog(source));self.assertEqual(source,before);self.assertEqual(len(a['cases']),12)
        self.assertEqual(len({(c['probe_block'],c['probe_stage'],c['probe_heading']) for c in a['cases']}),12)
        self.assertEqual({c['probe_spawn_s'] for c in a['cases']},{2.5,6.1});self.assertEqual({c['initial_yaw_deg'] for c in a['cases']},{-3,5})
    def test_along_route_hook_keeps_original_default_and_tangent(self):
        points=[dict(s=0,x=0,y=0,z=1,yaw=90),dict(s=10,x=10,y=0,z=1,yaw=90)];p=probe_point(points,6.1)
        self.assertAlmostEqual(p['x'],6.1);self.assertEqual(p['yaw'],0);self.assertIs(RouteEnvironment.route_spawn_point(None,{'points':points}),points[0])
        with self.assertRaises(ValueError):probe_point(points,-1)
    def test_original_six_reset_limit_and_probe_caps_are_distinct(self):
        self.assertEqual(DirectedEnvironment.MAX_RESETS,6);e=object.__new__(StateProbeEnvironment);e.reset_count=12
        with self.assertRaises(ValueError):e.reset_route(1,'x','collect')
        e.action_index=100
        with self.assertRaises(ValueError):e.teacher_step()
    def test_weather_is_fixed_independently_of_new_reset_seed(self):
        e=object.__new__(StateProbeEnvironment)
        with patch.object(DirectedEnvironment,'seeded_weather',lambda self,rng:rng.random()):
            self.assertEqual(e.seeded_weather(random.Random(1)),e.seeded_weather(random.Random(2)))
    def test_episode_decision_never_drops_missed_targets(self):
        p={'min_qualified_per_episode':3,'min_consecutive_obvious':3};episodes=[dict(stage='late',heading_group='negative',primary_qualified=3,models={'a':{'max_primary_obvious_run':3,'primary_positive':3}}) for _ in range(3)]
        self.assertEqual(decision(episodes,'a',p),'supports_local_fixed_weather_observation');episodes[2]['primary_qualified']=0
        self.assertEqual(decision(episodes,'a',p),'insufficient_target_coverage')
        for e in episodes:e['primary_qualified']=3;e['models']['a']={'max_primary_obvious_run':0,'primary_positive':0}
        self.assertEqual(decision(episodes,'a',p),'counterevidence_to_uniform_positive_prediction')
    def test_runs_and_primary_state_do_not_bridge_gaps_or_expand_window(self):
        rows=[{'source_frame':str(i),'on':on} for i,on in [(1,True),(2,True),(4,True),(5,False),(6,True)]];self.assertEqual(longest_run(rows,lambda r:r['on']),2)
        p=dict(first_teacher_steps=10,speed=[2.75,3.25],cte=[.55,.9],progress={'late':[4.8,7.8]},heading={'negative':[-.15,-.02]});r=dict(step=1,speed=3,cte=.7,route_s=6.1,heading=-.08);case=dict(probe_stage='late',probe_heading='negative')
        self.assertTrue(state_hit(r,case,p));self.assertFalse(state_hit(dict(r,step=11),case,p))
if __name__=='__main__':unittest.main()
