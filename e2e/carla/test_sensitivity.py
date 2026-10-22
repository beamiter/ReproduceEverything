import unittest
import numpy as np
from analyze_sensitivity import sign,distribution,correlation
from sensitivity_data import REGIONS
class SensitivityTests(unittest.TestCase):
    def test_deadband_does_not_report_zero_crossing_noise_as_sign_flip(self):
        self.assertEqual(sign([-.03,-.02,0,.02,.03]).tolist(),[-1,0,0,0,1])
    def test_regions_partition_native_rows_without_semantic_assumption(self):
        rows=[i for start,stop in REGIONS.values() for i in range(start,stop)]
        self.assertEqual(rows,list(range(40)))
    def test_signed_error_statistics_and_constant_correlation(self):
        values=distribution([-2,1,4]);self.assertEqual(values['n'],3);self.assertEqual(values['mean'],1);self.assertEqual(values['maximum'],4)
        self.assertIsNone(correlation([1,1,1],[2,3,4]));self.assertAlmostEqual(correlation([1,2,3],[2,4,6]),1.)
if __name__=='__main__':unittest.main()
