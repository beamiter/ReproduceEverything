import copy, unittest
from analyze_reflection_contract import summarize

class BranchDecompositionTests(unittest.TestCase):
    def row(self,a,b,p,episode='one'):
        return dict(target_steer='-.1',raw_original_steer=str(a),corrected_mirror_steer=str(b),projected_steer=str(p),episode=episode)

    def test_larger_bad_mirror_overrides_correct_original(self):
        rows=[self.row(-.2,.4,.1),self.row(-.3,.5,.1)]
        old=copy.deepcopy(rows);r=summarize(rows)
        self.assertEqual(r['branches']['projected']['obvious_wrong_sign'],2)
        self.assertEqual(r['branches']['raw_original']['obvious_wrong_sign'],0)
        self.assertEqual(r['original_correct_overridden_by_larger_bad_mirror'],2)
        self.assertEqual(r['episodes'],1);self.assertEqual(rows,old)

    def test_near_zero_is_not_obvious_wrong_sign(self):
        r=summarize([self.row(.01,.02,.015)])
        self.assertEqual(r['branches']['projected']['obvious_wrong_sign'],0)
        self.assertEqual(r['original_correct_overridden_by_larger_bad_mirror'],0)

if __name__=='__main__':unittest.main()
