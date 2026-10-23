import unittest
from multiroad_catalog import physical_roads,validate
from multiroad_dataset import unique_even,unique_episode_even
from collections import Counter

def catalog(town,roads):return dict(map=town,cases=[dict(points=[dict(road=r) for r in roads])])

class MultiroadCatalogTests(unittest.TestCase):
    def pools(self):return catalog('Town01',[20,22,5,15]),catalog('Town02',[17,10,13,19]),catalog('Town01',[11,19,0,8])
    def test_full_route_tails_and_map_identity(self):
        t,d,e=self.pools();sets=validate(t,d,e);self.assertIn(('Town01',13),sets['train']);self.assertIn(('Town02',13),sets['development']);self.assertNotIn(('Town01',13),sets['development'])
    def test_opposite_lane_or_tail_is_not_an_independent_road(self):
        t,d,e=self.pools()
        with self.assertRaises(ValueError):validate(t,catalog('Town01',[20]),e)
        with self.assertRaises(ValueError):validate(t,d,catalog('Town01',[5]))
    def test_protected_evaluation_cannot_enter_train_or_development(self):
        t,d,e=self.pools()
        with self.assertRaises(ValueError):validate(catalog('Town01',[14]),d,e)
        with self.assertRaises(ValueError):validate(t,catalog('Town02',[2,18]),e)
    def test_time_sampling_is_unique_and_excludes_previously_selected_pixels(self):
        rows=[dict(source_frame=str(i),tensor_sha256=str(i//2)) for i in range(12)];a=unique_even(rows,4,{'0'});self.assertEqual(a,unique_even(rows,4,{'0'}));self.assertEqual(len({r['tensor_sha256'] for r in a}),4);self.assertNotIn('0',{r['tensor_sha256'] for r in a})
    def test_insufficient_independent_pixels_are_not_repeated(self):
        with self.assertRaises(ValueError):unique_even([dict(source_frame=str(i),tensor_sha256='same') for i in range(20)],16,set())
    def test_supplement_preserves_three_episode_quotas(self):
        rows=[dict(episode=e,source_frame=str(i),tensor_sha256=e+str(i)) for e in ('base','extra_a','extra_b') for i in range(10)]
        chosen=unique_episode_even(rows,16,set());self.assertEqual(Counter(r['episode'] for r in chosen),dict(base=6,extra_a=5,extra_b=5));self.assertEqual(len({r['tensor_sha256'] for r in chosen}),16);self.assertEqual(chosen,unique_episode_even(list(reversed(rows)),16,set()))
    def test_episode_shortage_cannot_be_hidden_by_other_episode(self):
        rows=[dict(episode=e,source_frame=str(i),tensor_sha256=e+str(i)) for e,n in [('base',20),('extra_a',4),('extra_b',20)] for i in range(n)]
        with self.assertRaises(ValueError):unique_episode_even(rows,16,set())
    def test_duplicate_pixels_across_resets_are_not_independent_inputs(self):
        rows=[dict(episode=e,source_frame=str(i),tensor_sha256=str(i)) for e in ('base','extra_a','extra_b') for i in range(10)]
        with self.assertRaises(ValueError):unique_episode_even(rows,16,set())

if __name__=='__main__':unittest.main()
