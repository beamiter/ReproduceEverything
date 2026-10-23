import pathlib,tempfile,unittest
import numpy as np
from identifiability_audit import input_hash,tensor
from analyze_identifiability import first_persistent,nearest


class IdentifiabilityTests(unittest.TestCase):
    def test_streak_requires_contiguous_source_steps(self):
        self.assertIsNone(first_persistent([1,3,4],[.1,.1,.1]));self.assertEqual(first_persistent([1,2,3,4],[.01,.1,.1,.1]),2)
    def test_error_threshold_is_strict_and_does_not_confuse_sign(self):
        self.assertIsNone(first_persistent([1,2,3],[.05,.05,.05]));self.assertEqual(first_persistent([1,2,3],[.051,.051,.051]),1)
    def test_nearest_uses_declared_RMS_and_reports_no_support(self):
        ids,dist=nearest([[0.,0.]],[[3.,4.],[0.,2.]])
        self.assertEqual(ids.tolist(),[1]);self.assertAlmostEqual(dist[0],np.sqrt(2));self.assertEqual(nearest([[0]],[]),(None,None))
    def test_input_identity_includes_speed_and_navigation(self):
        x=np.zeros((64,40,3),np.float32);h=input_hash(x,3.,2);self.assertNotEqual(h,input_hash(x,2.,2));self.assertNotEqual(h,input_hash(x,3.,1))
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'image.rgb';p.write_bytes(bytes([255,0,0])*64*40);y=tensor(p);self.assertTrue(np.all(y[:,:,0]==1));self.assertTrue(np.all(y[:,:,1:]==0))


if __name__=='__main__':unittest.main()
