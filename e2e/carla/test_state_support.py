import unittest,math
from state_support_audit import select_reference,VARIABLES

class StateSupportTests(unittest.TestCase):
    def point(self,i,frame=10,side='left',**values):return dict(id=i,frame=frame,side=side,**{k:values.get(k,0.) for k in VARIABLES})
    def limits(self):return {k:1. for k in VARIABLES}
    def test_all_gates_must_pass_and_closest_failure_is_not_a_match(self):
        q=self.point(1);r=self.point(2,cte=1.01);a=select_reference(q,[r],self.limits());self.assertFalse(a['matched']);self.assertIsNone(a['chosen']);self.assertEqual(a['closest']['violations'],['cte'])
    def test_boundary_inclusive_and_tie_uses_earliest_source_frame(self):
        q=self.point(1);a=select_reference(q,[self.point(2,frame=20,cte=1.),self.point(3,frame=10,cte=1.)],self.limits());self.assertTrue(a['matched']);self.assertEqual(a['chosen']['reference_id'],3)
    def test_wrong_direction_and_no_reference_do_not_supply_support(self):
        self.assertFalse(select_reference(self.point(1),[self.point(2,side='right')],self.limits())['matched']);self.assertIsNone(select_reference(self.point(1),[],self.limits())['closest'])
    def test_selection_ignores_errors_predictions_and_visual_features(self):
        q=self.point(1);a=self.point(2,speed=.1);a.update(prediction=100,error=100);b=self.point(3,speed=.2);b.update(prediction=0,error=0);self.assertEqual(select_reference(q,[b,a],self.limits())['chosen']['reference_id'],2)
    def test_heading_difference_wraps_without_relaxing_other_gates(self):
        q=self.point(1,heading=math.pi-.01);r=self.point(2,heading=-math.pi+.01);limits=self.limits();limits['heading']=.021;self.assertTrue(select_reference(q,[r],limits)['matched'])

if __name__=='__main__':unittest.main()
