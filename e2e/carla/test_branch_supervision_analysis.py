import copy, unittest
from analyze_branch_supervision import assess

class BranchSupervisionGateTests(unittest.TestCase):
    def fixture(self):
        def arm(name,mae):
            part={s:dict(samples=20,steer_mae=mae,steer_max=.1,drive_mae=.02,obvious_wrong_sign=0) for s in ('left','right')}
            return dict(arm=name,inference_projection=True,parameters=36626,updates=800,sample_exposure=51200,
                cnn_view_exposure=102400,initial_parameter_sha256='same',final=dict(development=dict(composed=dict(parts=part),original_branch=dict(steer_mae=.001))))
        return [arm('mean_only',.06),arm('separate',.03)]

    def test_composed_gate_passes_without_mutation(self):
        r=self.fixture();before=copy.deepcopy(r);self.assertTrue(assess(r)['accepted']);self.assertEqual(r,before)

    def test_good_branch_does_not_override_bad_composition(self):
        r=self.fixture();r[1]['final']['development']['composed']['parts']['left']['steer_mae']=.06
        self.assertFalse(assess(r)['accepted'])

    def test_inference_must_stay_projected(self):
        r=self.fixture();r[1]['inference_projection']=False
        with self.assertRaises(ValueError):assess(r)

    def test_exposure_must_be_matched(self):
        r=self.fixture();r[1]['sample_exposure']+=64
        with self.assertRaises(ValueError):assess(r)

if __name__=='__main__':unittest.main()
