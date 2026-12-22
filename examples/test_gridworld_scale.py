"""DSW tests for compact scale archives and independent export corruption checks."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_gridworld_scale import POLICY, SUMMARY, cohort_table, coverage, merge, oracle, rollout, setup, validate

ROOT = Path(__file__).resolve().parents[1]


class ScaleTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.rows, self.policy = [], []
        self.keys = set()
        layout = '5x6-gate'
        cells = setup(layout)[3]
        _, q = oracle(layout)
        actions = ''.join(str(q[c].index(max(q[c]))+1) for c in cells)
        counts = rollout(layout, actions)
        for schedule in ('constant', 'step', 'scaled'):
            for update in (600, 1200):
                key = layout, 9616, '0.0', schedule, update
                self.keys.add(key)
                identity = dict(zip(SUMMARY[:5], key))
                self.rows.append(dict(identity, **counts, q_mae=0., q_max_error=0., trace_sha256='a'*64, actions=actions))
                for i, cell in enumerate(cells):
                    self.policy.append(dict(identity, row=cell[0], col=cell[1], action=int(actions[i]),
                                            **dict(zip(POLICY[8:12], q[cell])),
                                            **dict(zip(POLICY[12:], [16*update if i==0 else 0, 0, 0, 0]))))

    def write(self):
        for name, fields, rows in (('summary', SUMMARY, self.rows), ('policy', POLICY, self.policy)):
            with (self.directory/(name+'.csv')).open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

    def check(self, details=True):
        self.write()
        with patch('check_gridworld_scale.coverage', return_value=self.keys):
            return validate(self.directory, details=details)

    def test_complete_synthetic_exports(self):
        self.assertEqual(self.check(), (6, 168))
        self.assertEqual(self.check(False), (6, 0))
        self.assertEqual(self.rows[0]['shortest'], 28)

    def test_missing_checkpoint(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, 'Cartesian coverage'):
            self.check()

    def test_invalid_actions(self):
        self.rows[0]['actions'] = '0'*28
        with self.assertRaisesRegex(ValueError, 'invalid actions'):
            self.check(False)

    def test_wrong_rollout(self):
        self.rows[0]['successes'] = 0
        with self.assertRaisesRegex(ValueError, 'successes rollout'):
            self.check(False)

    def test_nonfinite_error(self):
        self.rows[0]['q_mae'] = 'nan'
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.check(False)

    def test_prefix_trace(self):
        self.rows[2]['trace_sha256'] = 'b'*64
        with self.assertRaisesRegex(ValueError, 'paired prefix'):
            self.check(False)

    def test_duplicate_cell(self):
        self.policy.append(self.policy[0].copy())
        with self.assertRaisesRegex(ValueError, 'duplicate policy cell'):
            self.check()

    def test_first_argmax(self):
        self.policy[0].update(q_up=2., q_down=2., action=2)
        with self.assertRaisesRegex(ValueError, 'first argmax'):
            self.check()

    def test_q_error(self):
        self.rows[0]['q_max_error'] = .1
        with self.assertRaisesRegex(ValueError, 'Q max error'):
            self.check()

    def test_draw_total(self):
        self.policy[0]['n_up'] += 1
        with self.assertRaisesRegex(ValueError, 'draw total'):
            self.check()

    def test_uniform_draw_pairing(self):
        # Preserve total counts while changing the schedule's sampled transitions.
        self.policy[84]['n_up'] -= 1
        self.policy[84]['n_down'] += 1
        with self.assertRaisesRegex(ValueError, 'uniform draws'):
            self.check()

    def test_full_coverage_specification(self):
        keys = coverage()
        self.assertEqual(len(keys), 2948)
        self.assertIn(('8x9-gate', 9627, '0.6', 'scaled', 12000), keys)
        self.assertIn(('4x4-center', 9602, '0.0', 'step', 600), keys)
        self.assertNotIn(('4x4-gate', 9602, '0.0', 'step', 600), keys)
        self.assertNotIn(('4x4-center', 9616, '0.0', 'scaled', 600), keys)

    def test_full_archived_summary(self):
        study = ROOT/'evidence/gridworld-scale'
        self.assertEqual(validate(study, reference=ROOT/'evidence/gridworld-stability/native/summary.csv'), (2948, 0))
        rows = list(cohort_table(study))
        self.assertEqual(len(rows), 320)
        for row in rows:
            factor = setup(row['layout'])[-1]
            self.assertEqual(row['updates'], row['base'] * (factor if row['basis']=='draws' else 1))
            self.assertEqual(row['starts'], 12*14*factor)
            self.assertEqual(row['improved']+row['worse']+row['tied'], 12)
            if row['schedule']=='constant':
                self.assertEqual(row['tied'], 12)

    def test_merge_rejects_overlapping_or_incomplete_runs(self):
        out = self.directory/'merged'
        self.write()
        with self.assertRaisesRegex(ValueError, 'Cartesian coverage'):
            merge([self.directory], out)
        self.assertFalse(out.exists())
        with patch('check_gridworld_scale.coverage', return_value=self.keys):
            with self.assertRaisesRegex(ValueError, 'duplicate summary'):
                merge([self.directory, self.directory], out)
            self.assertFalse(out.exists())
            self.assertEqual(merge([self.directory], out), (6, 168))
            with self.assertRaisesRegex(ValueError, 'new output'):
                merge([self.directory], out)


if __name__ == '__main__':
    unittest.main()
