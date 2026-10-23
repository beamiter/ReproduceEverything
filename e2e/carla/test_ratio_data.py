import unittest
from freeze_ratio import thin_episode
class RatioInputTests(unittest.TestCase):
    def test_thinning_uses_real_frame_gaps_and_is_not_new_independent_events(self):
        rows=[dict(index=i,source_frame=i,episode='one') for i in range(26)]
        selected=thin_episode(rows,8);self.assertEqual(len(selected),8)
        self.assertTrue(all(b['source_frame']-a['source_frame']>=3 for a,b in zip(selected,selected[1:])))
        self.assertEqual(len({r['episode'] for r in selected}),1)
        with self.assertRaises(ValueError):thin_episode(rows,16)
        with self.assertRaises(ValueError):thin_episode(rows,27)
if __name__=='__main__':unittest.main()
