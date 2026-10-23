import unittest,math
from sign_audit import wrong,runs,pursuit_geometry
class SignAuditTests(unittest.TestCase):
    def test_thresholds_and_zero_prediction_are_explicit(self):
        self.assertFalse(wrong(.02,-.5));self.assertTrue(wrong(.021,-.001))
        self.assertFalse(wrong(.021,-.001,pred_margin=.02));self.assertFalse(wrong(.5,0))
        self.assertTrue(wrong(-.5,.5));self.assertFalse(wrong(-.5,-.5))
    def test_sparse_frames_and_episode_boundaries_never_join_runs(self):
        rows=[dict(episode=e,source_frame=f,target_steer=-.2,raw_steer=.2) for e,f in [('a',1),('a',2),('a',4),('b',5)]]
        self.assertEqual([r['frames'] for r in runs(rows)],[2,1,1])
        rows[1]['raw_steer']=-.2;self.assertEqual([r['frames'] for r in runs(rows)],[1,1,1])
    def test_planar_teacher_reflection_checks_sign_without_physics_claim(self):
        points=[dict(x=i,y=0,s=i,yaw=0) for i in range(12)]
        positive=dict(route_s=3,cte=.3,heading=0,raw_steer=-.1)
        negative=dict(route_s=3,cte=-.3,heading=0,raw_steer=.1)
        a=pursuit_geometry(points,positive,2);b=pursuit_geometry(points,negative,2)
        self.assertLess(a['pursuit_numerator'],0);self.assertGreater(b['pursuit_numerator'],0)
        self.assertAlmostEqual(a['pursuit_numerator'],-b['pursuit_numerator']);self.assertTrue(a['pursuit_sign_matches_raw'])
    def test_projection_reconstruction_is_translation_invariant(self):
        points=[dict(x=i,y=0,s=i,yaw=0) for i in range(12)];shifted=[dict(p,x=p['x']+100,y=p['y']-70) for p in points]
        row=dict(route_s=3,cte=.2,heading=.04,raw_steer=-.1)
        self.assertAlmostEqual(pursuit_geometry(points,row,2)['pursuit_numerator'],pursuit_geometry(shifted,row,2)['pursuit_numerator'])
if __name__=='__main__':unittest.main()
