"""Synthetic corruption tests for the independent stability export validator."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_gridworld_stability import CELLS, POLICY, SUMMARY, assess, cohort_table, oracle, validate


class ArchivedPolicies(unittest.TestCase):
    def test_full_studies_and_original_checkpoints(self):
        evidence = Path(__file__).resolve().parents[1] / 'evidence'
        for name in ('native', 'controlled'):
            with self.subTest(name=name):
                directory = evidence / 'gridworld-stability' / name
                reference = evidence / 'gridworld-replay' / f'dsw-{name}.csv'
                self.assertEqual(validate(directory, reference=reference), (300, 4200))
                report = list(cohort_table(directory))
                self.assertEqual([r['starts'] for r in report], [42]*4 + [168]*4)
                expected = [7, 12, 2 if name == 'native' else 3, 12]
                self.assertEqual([r['perfect_at_all_three'] for r in report[4:]], expected)


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        _, values = oracle()
        policy = {cell: dict(q=q, action=q.index(max(q))+1) for cell, q in values.items()}
        counts, mae, maximum = assess(policy)
        self.summaries, self.policies = [], []
        for alpha in ('0.0', '0.6'):
            for schedule in ('constant', 'step'):
                for updates in (600, 1200):
                    identity = dict(seed=9601, alpha=alpha, schedule=schedule, updates=updates)
                    self.summaries.append(dict(identity, **counts, q_mae=mae, q_max_error=maximum, trace_sha256='a'*64))
                    for i, cell in enumerate(CELLS):
                        q = values[cell]
                        draws = [16*updates if i == 0 else 0, 0, 0, 0]
                        self.policies.append(dict(identity, row=cell[0], col=cell[1], action=q.index(max(q))+1,
                                                  **dict(zip(POLICY[7:11], q)), **dict(zip(POLICY[11:], draws))))

    def write(self):
        for name, fields, rows in (('summary', SUMMARY, self.summaries), ('policy', POLICY, self.policies)):
            with (self.directory/(name+'.csv')).open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

    def reject(self, message):
        self.write()
        with self.assertRaisesRegex(ValueError, message):
            validate(self.directory, smoke=True)

    def test_complete_synthetic_oracle(self):
        self.write()
        self.assertEqual(validate(self.directory, smoke=True), (8, 112))
        self.assertEqual(assess({c: dict(q=q, action=q.index(max(q))+1) for c, q in oracle()[1].items()})[0],
                         dict(shortest=14, successes=14, traps=0, cutoff=0))

    def test_missing_checkpoint(self):
        self.summaries.pop()
        self.reject('Cartesian coverage')

    def test_duplicate_cell(self):
        self.policies.append(self.policies[0].copy())
        self.reject('duplicate policy cell')

    def test_action_tie_uses_first(self):
        self.policies[0].update(q_up=2., q_down=2., action=2)
        self.reject('first argmax')

    def test_nonfinite_q(self):
        self.policies[0]['q_up'] = 'NaN'
        self.reject('finite')

    def test_draw_total(self):
        self.policies[0]['n_up'] += 1
        self.reject('draw total')

    def test_rollout_count(self):
        self.summaries[0]['successes'] -= 1
        self.reject('successes rollout count')

    def test_q_error(self):
        self.summaries[0]['q_mae'] = .1
        self.reject('Q mean error')

    def test_prefix_trace(self):
        self.summaries[2]['trace_sha256'] = 'b'*64
        self.reject('paired prefix trace')

    def test_decreasing_draw_count(self):
        self.policies[14].update(n_up=0, n_right=16*1200)
        self.reject('cumulative draws decrease')

    def test_inconsistent_prefix_despite_matching_digest(self):
        self.policies[28].update(n_up=0, n_right=16*600)
        self.reject('paired 600-update policy')

    def test_uniform_counts_must_stay_paired(self):
        self.policies[14].update(n_up=16*1200-1, n_right=1)
        self.reject('uniform draw counts')

    def test_reference(self):
        self.write()
        fields = ['seed', 'alpha', 'updates', 'shortest', 'successes', 'traps', 'cutoff',
                  'q_mae', 'q_max_error', 'trace_sha256']
        reference = self.directory/'reference.csv'
        def save():
            with reference.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows)
        rows = [r.copy() for r in self.summaries if r['schedule']=='constant' and r['updates']==1200]
        save()
        validate(self.directory, smoke=True, reference=reference)
        rows[0]['updates'] = 1199
        save()
        with self.assertRaisesRegex(ValueError, 'reference budget'):
            validate(self.directory, smoke=True, reference=reference)
        rows[0]['updates'] = 1200
        rows[0]['trace_sha256'] = 'b'*64
        save()
        with self.assertRaisesRegex(ValueError, 'reference trace'):
            validate(self.directory, smoke=True, reference=reference)


if __name__ == '__main__':
    unittest.main()
