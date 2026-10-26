import copy
import hashlib
import math
import unittest
from train_coverage_selection import (select_pair, validate, check_isolation,
                                      group, distance, scales, maximin)


def fixture():
    rows = []
    for side, road in [('left',20), ('right',22), ('straight',13)]:
        for i in range(8):
            ident = side+str(i)
            rows.append(dict(id=ident, split='train', map='Town01', road=road,
                source_dataset=side, episode=1, frame=i, side=side, driver='teacher',
                input_sha256=hashlib.sha256(ident.encode()).hexdigest(),
                image_sha256=hashlib.sha256(('image'+ident).encode()).hexdigest(),
                speed=3., cte=i*.01, heading=i*.001, progress=float(i),
                curvature=i*.002, desired_steer=i*.01))
    return rows, [s+str(i) for s in ('left','right','straight') for i in (0,1)]


class SelectionTests(unittest.TestCase):
    def test_repeatable_and_order_invariant(self):
        pool, ids = fixture()
        a = select_pair(pool, ids); b = select_pair(list(reversed(pool)), ids)
        self.assertEqual(a['candidate_ids'], b['candidate_ids'])
        self.assertEqual(a['pool_sha256'], b['pool_sha256'])

    def test_same_slots_groups_budget_unique(self):
        pool, ids = fixture(); out = select_pair(pool, ids); by = {r['id']:r for r in pool}
        self.assertEqual(len(set(out['candidate_ids'])), len(ids))
        self.assertEqual([group(by[i]) for i in ids], [group(by[i]) for i in out['candidate_ids']])

    def test_covers_synthetic_tail(self):
        pool, ids = fixture(); out = select_pair(pool, ids)
        for side in out['train_joint_coverage'].values():
            self.assertLess(side['coverage']['max_joint_distance'], side['fixed']['max_joint_distance'])

    def test_joint_not_marginal(self):
        pool, _ = fixture(); a = pool[0]; b = dict(a, cte=1, heading=0); c = dict(a, cte=0, heading=1)
        q = dict(a, cte=1, heading=1); scale = {k:1 for k in scales(pool)}
        self.assertGreater(min(distance(q,r,scale) for r in (b,c)), 0)

    def test_reject_dev_and_test(self):
        for split in ('dev','test'):
            pool,_ = fixture(); pool[0]['split']=split
            with self.assertRaises(ValueError): validate(pool)

    def test_reject_extra_prediction_feature(self):
        pool,_ = fixture(); pool[0]['dev_error']=.3
        with self.assertRaises(ValueError): validate(pool)

    def test_reject_nonfinite(self):
        for value in (math.nan, math.inf, -math.inf, True):
            pool,_ = fixture(); pool[0]['speed']=value
            with self.assertRaises(ValueError): validate(pool)

    def test_duplicate_source_and_input(self):
        for field in ('id','input_sha256','frame'):
            pool,_ = fixture(); pool[1][field]=pool[0][field]
            with self.assertRaises(ValueError): validate(pool)

    def test_missing_and_duplicate_baseline(self):
        pool,ids=fixture()
        for bad in (ids+ids[:1], ['missing'], []):
            with self.assertRaises(ValueError): select_pair(pool,bad)

    def test_unrepresented_episode_rejected(self):
        pool,ids=fixture(); pool[-1]['episode']=2
        with self.assertRaises(ValueError): select_pair(pool,ids)

    def test_heldout_rejects_entire_pool(self):
        pool,_ = fixture()
        for key,value in [('input_hashes',pool[0]['input_sha256']),
                          ('image_hashes',pool[0]['image_sha256']),
                          ('episodes',['left',1]), ('roads',['Town01',20])]:
            registry={k:[] for k in ('input_hashes','image_hashes','episodes','roads')}
            registry[key]=[value]; before=copy.deepcopy(pool)
            with self.assertRaises(ValueError): check_isolation(pool,registry)
            self.assertEqual(pool,before)

    def test_constant_dimensions_and_full_quota(self):
        pool,_=fixture(); group_rows=pool[:8]
        scale=scales(pool)
        self.assertEqual(scale['speed'],1)
        self.assertEqual({r['id'] for r in maximin(group_rows,8,scale)}, {r['id'] for r in group_rows})

    def test_disallowed_road(self):
        pool,_=fixture(); pool[0]['road']=14
        with self.assertRaises(ValueError): validate(pool)

    def test_bad_hash(self):
        pool,_=fixture(); pool[0]['image_sha256']='claimed-verified'
        with self.assertRaises(ValueError): validate(pool)


if __name__ == '__main__': unittest.main()
