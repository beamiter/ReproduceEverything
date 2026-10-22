import unittest
from scale_data import nested_side_order,development_rows,read_rows
class ScaleSelectionTests(unittest.TestCase):
    def test_nested_selection_is_deterministic_unique_and_retains_anchors(self):
        pool=[dict(index=i,episode='a' if i<10 else 'b',progress=i%10) for i in range(20)]
        a=nested_side_order(pool,[1,11],16);b=nested_side_order(pool,[1,11],16)
        self.assertEqual(a,b);self.assertEqual([r['index'] for r in a[:2]],[1,11]);self.assertEqual(len({r['index'] for r in a}),16)
        with self.assertRaises(ValueError):nested_side_order(pool,[30],16)
        with self.assertRaises(ValueError):nested_side_order(pool,[1],21)
    def test_development_selection_keeps_strata_and_refuses_insufficient_data(self):
        rows=[dict(role='development',side=s,driver=d,index=i) for s in ['left','right'] for d in ['teacher','learner'] for i in range(30)]
        chosen=development_rows(rows);self.assertEqual(len(chosen),96)
        self.assertEqual(len({(r['side'],r['driver']) for r in chosen}),4)
        with self.assertRaises(ValueError):development_rows(rows,count=31)
if __name__=='__main__':unittest.main()
