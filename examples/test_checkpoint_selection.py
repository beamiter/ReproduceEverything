"""Synthetic selection failures and the complete compact archive regression."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from checkpoint_selection import (CELLS,COHORTS,LAYOUT,REPORT,archive_bytes,assess,bellman_residual,
                                  csv_bytes,read_archive,verify,violations)
from check_gridworld_scale import oracle

ROOT = Path(__file__).resolve().parents[1]


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.patches = [patch('checkpoint_selection.SEEDS',range(9652,9653)),
                        patch('checkpoint_selection.CHECKPOINTS',(4500,5240,5260)),
                        patch('checkpoint_selection.EVALUATION',(5240,5260))]
        for context in self.patches:
            context.start()
            self.addCleanup(context.stop)
        _, q = oracle(LAYOUT)
        self.q = [v for cell in CELLS for v in q[cell]]
        self.optimal = ''.join(str(q[c].index(max(q[c]))+1) for c in CELLS)
        self.rows = [dict(seed=9652,updates=k,actions='1'*70 if k==4500 else self.optimal,
                          trace_sha256='a'*64,residual=r,selected_update=s)
                     for k,r,s in ((4500,.5,4500),(5240,.1,5240),(5260,.1,5240))]

    def test_controls_and_tie(self):
        per,frozen,residual = assess(self.rows)
        self.assertEqual(per['perfect'],2)
        self.assertEqual(frozen['zero_arrivals'],2)
        self.assertEqual(residual['perfect'],2)
        self.assertEqual(residual['selected_final'],5240)
        self.assertEqual(residual['starts'],140)

    def test_bellman_oracle(self):
        self.assertLess(bellman_residual(self.q),1e-14)
        changed = self.q.copy()
        # The gate exit is directly terminal, so its residual is known exactly.
        exit_index = CELLS.index((8,8))*4+3
        changed[exit_index] = 2.
        self.assertEqual(bellman_residual(changed),1.)

    def test_strict_ascent_rejects_walls_and_traps(self):
        self.assertEqual(violations(self.q),0)
        for cell,action in [((8,8),2),((7,8),4)]:
            q = self.q.copy()
            q[4*CELLS.index(cell)+action-1] = 1.25
            self.assertGreater(violations(q),0)
        self.assertGreater(violations([0.]*280),0)

    def test_guard_ignores_unqualified_minimum_and_counts_fallback(self):
        with patch.dict(COHORTS,guard=range(9652,9653)):
            rows = deepcopy(self.rows)
            for row,k in zip(rows,(4500,5240,5240)):
                row.update(guard_update=k,violations=int(k==4500))
            rows[0].update(residual=0.)
            rows[1].update(selected_update=4500)
            rows[2].update(selected_update=4500)
            guard = assess(rows,guard=True)[-1]
            self.assertEqual((guard['perfect'],guard['fallback'],guard['selected_final']),(2,0,5240))
            rows[1].update(violations=1)
            rows[2].update(guard_update=5260)
            self.assertEqual(assess(rows,guard=True)[-1]['fallback'],1)
            rows[1].update(guard_update=5260)
            with self.assertRaisesRegex(ValueError,'guard prefix'):
                assess(rows,guard=True)
            rows[0].update(violations=0)
            with self.assertRaisesRegex(ValueError,'strict ascent'):
                assess(rows,guard=True)

    def test_missing_checkpoint(self):
        with self.assertRaisesRegex(ValueError,'coverage'):
            assess(self.rows[:-1])

    def test_future_selection(self):
        self.rows[0]['selected_update']=5240
        with self.assertRaisesRegex(ValueError,'prefix minimum'):
            assess(self.rows)

    def test_latest_tie_is_rejected(self):
        self.rows[2]['selected_update']=5260
        with self.assertRaisesRegex(ValueError,'earliest tie'):
            assess(self.rows)

    def test_nan_residual(self):
        self.rows[1]['residual']=float('nan')
        with self.assertRaisesRegex(ValueError,'finite'):
            assess(self.rows)

    def test_negative_residual(self):
        self.rows[0]['residual']=-1.
        with self.assertRaisesRegex(ValueError,'negative'):
            assess(self.rows)

    def test_hash_and_actions(self):
        rows = deepcopy(self.rows)
        rows[0]['trace_sha256']='bad'
        with self.assertRaisesRegex(ValueError,'trace digest'):
            assess(rows)
        self.rows[0]['actions']='0'*70
        with self.assertRaisesRegex(ValueError,'invalid actions'):
            assess(self.rows)

    def test_deterministic_archive_and_report(self):
        self.assertEqual(archive_bytes(self.rows),archive_bytes(self.rows))
        self.assertEqual(archive_bytes(self.rows)[4:8],b'\0\0\0\0')
        with TemporaryDirectory() as directory:
            path,report = Path(directory)/'selection.csv.gz',Path(directory)/'counts.csv'
            path.write_bytes(archive_bytes(self.rows))
            report.write_bytes(csv_bytes(assess(self.rows),REPORT))
            self.assertEqual(len(read_archive(path)),3)
            self.assertEqual(len(verify(path,report)),3)
            report.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'report differs'):
                verify(path,report)

    def test_full_archive(self):
        # Undo the small synthetic specification for the fixed 24-seed archive.
        for context in self.patches:
            context.stop()
        d = ROOT/'evidence/gridworld-refresh'
        self.assertEqual(len(verify(d/'selection.csv.gz',d/'selection-counts.csv')),72)
        self.assertEqual(len(verify(d/'guard.csv.gz',d/'guard-counts.csv',guard=True)),96)


if __name__=='__main__':
    unittest.main()
