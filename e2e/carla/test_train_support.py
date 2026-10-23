import unittest
from train_support import signclass,difference,admissible,match,bipartite_bound,CALIPERS

def row(uid,episode='e',frame=10,**kwargs):
    x=dict(uid=uid,role='train',driver='learner',side='right',road=13,lane=-1,speed=2.,cte=.5,heading=.05,progress=5.,desired_steer=-.1,desired_drive=.2,cloudiness=10.,sun_altitude=60.,sun_azimuth=0.,episode=episode,source_frame=frame,tensor_sha256=uid)
    x.update(kwargs);return x

class SupportTests(unittest.TestCase):
    def test_sign_boundary_and_circular_weather(self):
        self.assertEqual([signclass(x) for x in [-.021,-.02,0,.02,.021]],['negative','near_zero','near_zero','near_zero','positive'])
        self.assertEqual(difference(row('a',sun_azimuth=359),row('b',sun_azimuth=1),'sun_azimuth'),2)
    def test_joint_hard_calipers_role_and_side(self):
        a=row('a',cte=0.);b=row('b',cte=.15)
        self.assertTrue(admissible(a,b,CALIPERS))
        self.assertFalse(admissible(a,row('c',cte=.151),CALIPERS))
        for change in [dict(role='development'),dict(driver='teacher'),dict(side='left'),dict(desired_steer=.1)]:self.assertFalse(admissible(a,row('c',**change),CALIPERS))
    def test_upper_bound_does_not_reuse_candidate(self):
        self.assertEqual(bipartite_bound([[0],[0]]),1);self.assertEqual(bipartite_bound([[0,1],[0]]),2)
    def test_spacing_can_make_unconstrained_bound_unattainable(self):
        anchors=[row('a'+str(i)) for i in range(3)];candidates=[row('b'+str(i),frame=10+i) for i in range(3)]
        x=match(anchors,candidates,CALIPERS);self.assertEqual(x['unconstrained_upper'],3);self.assertEqual(x['matched'],1);self.assertEqual(x['status'],'optimal')
    def test_independent_episode_goal_is_separate_from_frame_count(self):
        anchors=[row('a'+str(i)) for i in range(3)];single=[row('b'+str(i),frame=10+3*i) for i in range(3)]
        self.assertEqual(match(anchors,single,CALIPERS,required=3,min_episodes=3)['status'],'infeasible')
        multiple=[row('b'+str(i),episode='e'+str(i)) for i in range(3)]
        x=match(anchors,multiple,CALIPERS,required=3,min_episodes=3);self.assertEqual(x['status'],'feasible');self.assertEqual(len(x['episodes']),3)
    def test_identical_rgb_is_not_a_second_sample_even_with_new_episode(self):
        anchors=[row('a0'),row('a1')];candidates=[row('b0',episode='e0',tensor_sha256='same'),row('b1',episode='e1',tensor_sha256='same')]
        self.assertEqual(match(anchors,candidates,CALIPERS)['matched'],1)
    def test_budget_exhaustion_never_becomes_infeasibility(self):
        x=match([row('a')],[row('b')],CALIPERS,max_nodes=0)
        self.assertEqual(x['status'],'budget_exhausted');self.assertFalse(x['proven'])
if __name__=='__main__':unittest.main()
