"""Synthetic corruption checks and complete compact archive regression."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_gridworld_refresh import CELLS, EXIT, FIELDS, LAYOUT, forced_count, load, summarize, validate
from check_gridworld_scale import oracle, rollout

ROOT = Path(__file__).resolve().parents[1]


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        _, q = oracle(LAYOUT)
        actions = ''.join(str(q[c].index(max(q[c]))+1) for c in CELLS)
        counts = rollout(LAYOUT,actions)
        self.rows = []
        for arm in ('per','random','cycle','omit'):
            for update in (4500,4520,4540):
                self.rows.append(dict(seed=9622,arm=arm,updates=update,**counts,q_mae=0.,
                                      exit_action=int(actions[CELLS.index((8,8))]),q_right=q[8,8][3],
                                      q_other_max=max(q[8,8][:3]),exit_draws=10+(update-4500)//20,exit_age=0,max_age=0,
                                      forced_batches=0,forced_exit=0,trace_sha256='a'*64,actions=actions))

    def check(self,details=False):
        with (self.directory/'results.csv').open('w',newline='') as file:
            writer = csv.DictWriter(file,fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        with patch('check_gridworld_refresh.SEEDS',(9622,)), patch('check_gridworld_refresh.CHECKPOINTS',range(4500,4541,20)):
            return validate(self.directory,details)

    def test_complete(self):
        self.assertEqual(self.check(),(4,12))
        self.assertEqual(EXIT,256)
        self.assertEqual([forced_count(k) for k in (5220,5221,5230,5231)], [0,1,1,2])

    def test_missing_checkpoint(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError,'checkpoint coverage'):
            self.check()

    def test_noncontiguous_trial(self):
        self.rows.append(self.rows[0].copy())
        with self.assertRaisesRegex(ValueError,'noncontiguous'):
            self.check()

    def test_rollout_count(self):
        self.rows[0]['successes']=0
        with self.assertRaisesRegex(ValueError,'successes differs'):
            self.check()

    def test_nonfinite_q(self):
        self.rows[0]['q_right']='nan'
        with self.assertRaisesRegex(ValueError,'finite'):
            self.check()

    def test_exit_action(self):
        self.rows[0]['exit_action']=1
        with self.assertRaisesRegex(ValueError,'exit action'):
            self.check()

    def test_forced_batch_count(self):
        self.rows[3]['forced_batches']=1
        with self.assertRaisesRegex(ValueError,'forced batch count'):
            self.check()

    def test_age_bounds(self):
        self.rows[0]['exit_age']=1
        with self.assertRaisesRegex(ValueError,'draws or ages'):
            self.check()

    def test_age_inconsistent_with_count(self):
        self.rows[1]['exit_draws']=10
        with self.assertRaisesRegex(ValueError,'exit age inconsistent'):
            self.check()

    def test_prefix_hash(self):
        self.rows[3]['trace_sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'prefix differs'):
            self.check()

    def test_bad_hash(self):
        self.rows[0]['trace_sha256']='xyz'
        with self.assertRaisesRegex(ValueError,'trace digest'):
            self.check()

    def test_draw_file_size(self):
        (self.directory/'draws.u16').write_bytes(b'')
        with self.assertRaisesRegex(ValueError,'draw file size'):
            self.check(True)

    def test_complete_archive(self):
        directory = ROOT/'evidence/gridworld-refresh'
        self.assertEqual(validate(directory, reference=ROOT/'evidence/gridworld-scale/focus-9622.csv'),
                         (76, 17176))
        reports = list(summarize(load(directory)))
        with (directory/'paired.csv').open(newline='') as file:
            saved = list(csv.DictReader(file))
        self.assertEqual([{k:str(v) for k,v in r.items()} for r in reports],saved)
        self.assertTrue(all(row['checkpoints']==189 for row in reports))
        self.assertEqual(sum(row['cohort']=='new' for row in reports), 24*3)


if __name__=='__main__':
    unittest.main()
