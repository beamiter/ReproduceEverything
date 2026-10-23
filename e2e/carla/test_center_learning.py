import collections,unittest
from center_learning_experiment import uniform_episode_sample


class CenterLearningTests(unittest.TestCase):
    def test_uniform_episode_quotas_are_deterministic_unique_and_balanced(self):
        rows=[dict(side=side,episode=side+str(ep),source_frame=str(i)) for side,episodes in [('left',[1]),('right',[1,2])] for ep in episodes for i in range(5)]
        a=uniform_episode_sample(rows,per_side=4);self.assertEqual(a,uniform_episode_sample(rows,per_side=4));self.assertEqual(collections.Counter(r['side'] for r in a),dict(left=4,right=4));self.assertEqual(len({(r['episode'],r['source_frame']) for r in a}),8)
        self.assertEqual(collections.Counter(r['episode'] for r in a),dict(left1=4,right1=2,right2=2))

    def test_not_enough_unique_frames_is_not_repeated_or_relaxed(self):
        rows=[dict(side=side,episode=side,source_frame='1') for side in ('left','right')]
        with self.assertRaises(ValueError):uniform_episode_sample(rows,per_side=4)


if __name__=='__main__':unittest.main()
