import copy,unittest,math
from recovery_sidecar import rear_reference_offset
from road_experiment import validate_road_splits
class RoadSplits(unittest.TestCase):
    def test_rear_reference_matches_body_center_circle(self):
        self.assertEqual(rear_reference_offset(0.),0.)
        for k in (.05,.1,.16):
            offset=rear_reference_offset(k);radius=1/k
            self.assertAlmostEqual(math.hypot(radius-offset,1.4),radius)
            self.assertAlmostEqual(rear_reference_offset(-k),-offset)
        with self.assertRaises(ValueError):rear_reference_offset(1.)
    def cases(self):
        return {role:dict(map=town,cases=[dict(points=[dict(road=r) for r in roads])]) for role,town,roads in
            [('train','Town01',[1,2]),('validation','Town01',[3]),('road_test','Town01',[4]),('map_test','Town02',[5])]}
    def test_disjoint_maps_and_roads(self):
        self.assertEqual(validate_road_splits(self.cases())['train'],{('Town01',1),('Town01',2)})
    def test_exit_road_overlap_is_rejected_even_if_primary_roads_differ(self):
        c=self.cases();c['validation']['cases'][0]['points'].append(dict(road=2))
        with self.assertRaises(RuntimeError):validate_road_splits(c)
    def test_discarded_development_road_is_not_pristine_holdout(self):
        c=self.cases();c['road_test']['cases'][0]['points'].append(dict(road=11))
        with self.assertRaises(RuntimeError):validate_road_splits(c)
    def test_old_single_road_retained_task_is_excluded(self):
        c=self.cases();c['train']['cases'][0]['points'].append(dict(road=0))
        with self.assertRaises(RuntimeError):validate_road_splits(c)
    def test_old_strict_v3_retained_roads_are_excluded(self):
        c=self.cases();c['map_test']['cases'][0]['points'].append(dict(road=2))
        with self.assertRaises(RuntimeError):validate_road_splits(c)
if __name__=='__main__':unittest.main()
