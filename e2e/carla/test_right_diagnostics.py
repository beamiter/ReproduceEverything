import unittest
from right_curve_diagnostics import first_divergence

class CurveDivergenceTests(unittest.TestCase):
    def test_stationary_or_isolated_error_is_not_sustained(self):
        rows=[dict(step=i+1,speed=0,static_desired=.2,predicted_steer=0) for i in range(10)]
        self.assertIsNone(first_divergence(rows))
        for r in rows:r['speed']=2
        rows[3]['predicted_steer']=.2;rows[7]['predicted_steer']=.2
        self.assertIsNone(first_divergence(rows))
    def test_source_frame_action_error_precedes_response(self):
        rows=[dict(step=i+1,speed=2,static_desired=.2,predicted_steer=.2 if i<3 else 0) for i in range(10)]
        self.assertEqual(first_divergence(rows),4)

if __name__=='__main__':unittest.main()
