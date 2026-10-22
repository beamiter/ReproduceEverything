import unittest
from feedback_metrics import driver_for,pure_visual_result,compare_prefix
class FeedbackMetricTests(unittest.TestCase):
    def test_assisted_termination_before_pulse_is_not_pure_success(self):
        self.assertFalse(pure_visual_result(dict(mode='teacher_pulse',assisted=True,teacher_steps=0,success=True)))
        self.assertFalse(pure_visual_result(dict(mode='action_replay',assisted=True,success=True)))
        self.assertTrue(pure_visual_result(dict(mode='normal',assisted=False,success=False)))
    def test_driver_boundaries(self):
        self.assertEqual([driver_for('teacher_pulse',s) for s in [30,31,50,51]],['recorded','teacher','teacher','policy'])
        with self.assertRaises(ValueError):driver_for('unknown',1)
    def test_matching_controls_does_not_imply_matching_images_or_states(self):
        keys=['source_s','source_cte','source_heading','speed','next_s','next_cte','next_heading','next_speed']+[p+k for p in ['requested_','executed_'] for k in ['steer','throttle','brake']]
        a=dict.fromkeys(keys,'0');a['source_sha256']='a';b=dict(a,source_sha256='b',next_cte='.1')
        d=compare_prefix([a],[b]);self.assertTrue(d['controls_equal']);self.assertFalse(d['observations_equal']);self.assertFalse(d['observed_state_proxies_equal'])
if __name__=='__main__':unittest.main()
