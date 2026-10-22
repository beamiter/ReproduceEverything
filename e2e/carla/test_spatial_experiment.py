import unittest
from spatial_experiment import catalogs

class SpatialCatalogTests(unittest.TestCase):
    def fixture(self):
        return dict(map='Town01',cases=[dict(id=kind+'_center',road=13,road_kind=kind,lane=lane,command=2,points=[dict(road=13)],goal_s=20.) for kind,lane in [('left',1),('right',-1)]])
    def test_scope_is_training_road_not_unseen_road(self):
        d,seeds,v=catalogs(self.fixture())
        self.assertEqual(len(d['cases']),4);self.assertEqual(seeds,[320028,320025,370001,370002])
        self.assertEqual(len(v['cases']),6);self.assertEqual({c['road'] for c in v['cases']},{13})
    def test_new_perturbations_and_no_route_direction_input(self):
        _,_,v=catalogs(self.fixture())
        self.assertEqual({c['initial_offset_m'] for c in v['cases']},{-.25,0.,.25})
        self.assertTrue(all(c['command']==2 for c in v['cases']))

if __name__=='__main__':unittest.main()
