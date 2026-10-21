"""Strict evaluator counterexamples; no CARLA installation/server required."""
import math,unittest
from route_scenarios import score,project

class RouteScores(unittest.TestCase):
    def setUp(self):
        self.path=[dict(x=float(x),y=0.,s=float(x),yaw=0.) for x in range(0,42,2)]
    def test_distance_or_time_cannot_decide_success(self):
        for previous in (0.,1.):
            r=score(self.path,1.,0.,0.,0.,previous,40.)
            self.assertEqual(r['terminal'],0) # unlimited time and wheel motion do not matter
    def test_wrong_road_and_reverse_heading_fail(self):
        self.assertEqual(score(self.path,39.,5.,0.,3.,38.,40.)['terminal'],3)
        self.assertNotEqual(score(self.path,39.,0.,math.pi,3.,38.,40.)['terminal'],1)
    def test_shortcut_jump_and_backtrack_fail(self):
        self.assertNotEqual(score(self.path,39.,0.,0.,3.,0.,40.)['terminal'],1)
        self.assertEqual(score(self.path,19.,0.,0.,2.,24.,40.)['terminal'],4)
    def test_goal_and_stop_require_progress_pose_and_clearance(self):
        self.assertEqual(score(self.path,39.,0.,0.,3.,38.,40.)['terminal'],1)
        self.assertNotEqual(score(self.path,0.,0.,0.,0.,0.,24.,True,27.)['terminal'],1)
        self.assertNotEqual(score(self.path,24.,0.,0.,2.,23.,24.,True,4.)['terminal'],1)
        self.assertEqual(score(self.path,24.,0.,0.,0.,23.,24.,True,4.)['terminal'],1)
        self.assertEqual(score(self.path,24.,0.,0.,0.,23.,24.,True,1.)['terminal'],2)
        self.assertEqual(score(self.path,39.,0.,0.,3.,38.,40.,collisions=1)['terminal'],2)
    def test_loop_crossing_does_not_jump_to_later_segment(self):
        loop=[dict(x=x,y=y,s=s) for x,y,s in [(0,0,0),(10,0,10),(10,10,20),(0,10,30),(0,0,40),(10,0,50)]]
        self.assertEqual(project(loop,1.,0.,0.)[1],1.)
        self.assertNotEqual(score(loop,1.,0.,0.,3.,0.,50.)['terminal'],1)

if __name__=='__main__':unittest.main()
