import unittest
import numpy as np
from visual_coverage import pair_distances,region_features,nearest,pool_indices,state_nearest
class CoverageTests(unittest.TestCase):
    def test_fixed_distances_and_zero_features(self):
        d=pair_distances([[0,0],[1,1],[1,-1]],'rms');self.assertAlmostEqual(d[0,1],1);self.assertAlmostEqual(d[1,2],2**.5)
        c=pair_distances([[0,0],[0,0],[1,0],[-1,0]],'cosine');self.assertEqual(c[0,1],0);self.assertEqual(c[0,2],1);self.assertEqual(c[2,3],2)
        with self.assertRaises(ValueError):pair_distances([[1]],'selected_after_results')
    def test_regions_follow_raw_camera_top_bottom_and_rgb(self):
        rgb=np.zeros((40,64,3));rgb[:20,:,0]=1;rgb[20:,:,2]=1;f,names=region_features(rgb)
        self.assertEqual(len(f),48);self.assertEqual(f[names.index('upper_left_Rmean')],1);self.assertEqual(f[names.index('lower_right_Bmean')],1);self.assertEqual(f[names.index('upper_center_edge_x')],0)
    def test_exclusion_empty_stratum_and_deterministic_ties(self):
        rows=[dict(side='right',driver='learner',desired_steer=-.1,episode='a'),dict(side='right',driver='learner',desired_steer=.1,episode='b'),dict(side='left',driver='learner',desired_steer=-.1,episode='a')]
        self.assertEqual(pool_indices(rows,[0,1],2,'same_stratum'),[]);self.assertEqual(pool_indices(rows,[0,1],0,'loo'),[1]);self.assertEqual(pool_indices(rows,[0,1,2],0,'cross_episode_loo'),[1]);self.assertIsNone(nearest(np.zeros((3,3)),0,[]));self.assertEqual(nearest(np.zeros((3,3)),2,[0,1]),0)
    def test_joint_state_calipers_and_circular_weather(self):
        q=dict(speed=2,sun_azimuth=359);c=[dict(uid='a',speed=2.1,sun_azimuth=1),dict(uid='b',speed=3,sun_azimuth=359)];r=state_nearest(q,c,{'speed':.25,'sun_azimuth':15})
        self.assertEqual(r['nearest_uid'],'a');self.assertEqual(r['joint_matches'],1);self.assertAlmostEqual(r['normalized_differences']['sun_azimuth'],2/15);self.assertEqual(state_nearest(q,[],{'speed':.25}),{'reference_count':0})
if __name__=='__main__':unittest.main()
