import unittest
from gradient_protocol import group_counts
class GradientTests(unittest.TestCase):
    def test_exact_sign_groups_keep_near_zero_separate(self):
        rows=[dict(side='right',driver='learner',steer_target=x) for x in [-.021,-.02,0,.02,.021]]
        self.assertEqual(group_counts(rows),{'right_learner_negative':1,'right_learner_near_zero':3,'right_learner_positive':1})
    def test_side_and_source_are_separate_groups(self):
        rows=[dict(side=s,driver=d,steer_target=-.1) for s in ['left','right'] for d in ['teacher','learner']]
        self.assertEqual(len(group_counts(rows)),4)
if __name__=='__main__':unittest.main()
