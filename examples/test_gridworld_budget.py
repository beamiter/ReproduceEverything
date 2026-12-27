"""Regression tests for per-start detours, prefix choices and the transfer-study CSVs."""
import argparse
import csv
import itertools
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from check_gridworld_scale import LAYOUTS, setup
from gridworld_budget import _methods, _select, analyze, diagnostics, paired_budgets, write_report

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'evidence/gridworld-transfer'
GOLDEN = ROOT / 'evidence/gridworld-budget/cohorts.csv'
JULIA = None


class RouteTests(unittest.TestCase):
    def test_shortest_avoids_trap(self):
        # (2,4) has to move left to get around the trap at (3,4).
        self.assertEqual(diagnostics('4x4-gate', '22242224222423'),
                         dict(successes=14, shortest=14, traps=0, cutoff=0,
                              max_extra_steps=0, worst_row=1, worst_col=1))

    def test_detours_and_ties(self):
        # Starting in (1,3) goes left twice before heading for the goal.
        self.assertEqual(diagnostics('4x4-center', '22243243224222'),
                         dict(successes=14, shortest=12, traps=0, cutoff=0,
                              max_extra_steps=4, worst_row=1, worst_col=3))
        tied = diagnostics('4x4-center', '22243242234222')
        self.assertEqual((tied['shortest'], tied['max_extra_steps']), (10, 2))
        self.assertEqual((tied['worst_row'], tied['worst_col']), (1, 2))

    def test_failed_route_overrides_finite_detour(self):
        self.assertEqual(diagnostics('4x4-center', '22243242224221'),
                         dict(successes=11, shortest=10, traps=0, cutoff=3,
                              max_extra_steps=None, worst_row=1, worst_col=4))
        self.assertEqual(diagnostics('4x4-gate', '22242224224423'),
                         dict(successes=9, shortest=9, traps=5, cutoff=0,
                              max_extra_steps=None, worst_row=1, worst_col=3))

    def test_invalid_actions(self):
        for actions in ('', '1' * 13, '4' * 15, '0' * 14, '1' * 13 + 'x'):
            with self.subTest(actions=actions), self.assertRaisesRegex(ValueError, 'invalid actions'):
                diagnostics('4x4-center', actions)

    def test_invalid_budgets_before_archive_read(self):
        for budgets in ((), (-1,), (2, 2), (2.0,), (True,), ('2',), (sys.maxsize + 1,)):
            with self.subTest(budgets=budgets), self.assertRaisesRegex(ValueError, 'budget'):
                analyze('missing', budgets)

    def test_prefix_limits_ties_and_fallback(self):
        history = []
        methods = _methods((0, 1, 2))

        def add(k, extra, residual):
            history.append(dict(updates=k, max_extra_steps=extra, residual=residual))
            return _select(history, methods)

        picks, fallback = add(1, None, 0.01)
        self.assertEqual(set(picks.values()), {1})
        self.assertTrue(all(fallback[m] for m in methods))
        picks, fallback = add(2, 2, 0.4)
        self.assertEqual(set(picks.values()), {2})
        self.assertEqual(fallback, dict(latest=False, graph=False, bounded_0=True,
                                        bounded_1=True, bounded_2=False))
        picks, fallback = add(3, 0, 0.4)
        self.assertEqual(picks, dict(latest=3, graph=2, bounded_0=3, bounded_1=3, bounded_2=2))
        self.assertFalse(any(fallback.values()))
        self.assertEqual(set(add(4, 0, 0.3)[0].values()), {4})
        self.assertEqual(add(5, None, 0.1)[0],
                         dict(latest=5, graph=4, bounded_0=4, bounded_1=4, bounded_2=4))


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.cohorts = analyze(ARCHIVE)

    def test_evaluation_window(self):
        self.assertEqual(len(self.records), 5510)
        self.assertEqual(sum(r['evaluation'] for r in self.records), 3744)

        def trial(row):
            return row['layout'], row['seed'], row['alpha'], row['schedule']

        for (layout, seed, _, _), rows in itertools.groupby(self.records, trial):
            factor = setup(layout)[-1]
            expected = [] if seed in (9679, 9692) else [k * factor for k in range(1200, 2401, 100)]
            self.assertEqual([r['updates'] for r in rows if r['evaluation']], expected)

    def test_all_prefixes_against_running_minima(self):
        best = {}
        for row in self.records:
            trial = row['layout'], row['seed'], row['alpha'], row['schedule']
            self.assertEqual(row['picks']['latest'], row['updates'])
            self.assertFalse(row['fallback']['latest'])
            for method, limit in [('graph', float('inf')), ('bounded_0', 0), ('bounded_2', 2), ('bounded_4', 4)]:
                key = trial, method
                if row['successes'] == len(row['actions']) and row['max_extra_steps'] <= limit:
                    candidate = row['residual'], row['updates']
                    best[key] = min(best.get(key, candidate), candidate)
                self.assertEqual(row['fallback'][method], key not in best)
                self.assertEqual(row['picks'][method], best[key][1] if key in best else row['updates'])

    def test_original_cohort_scores(self):
        with (ARCHIVE / 'cohorts.csv').open(newline='') as file:
            original = [r for r in csv.DictReader(file) if r['method'] in ('latest', 'graph')]
        baseline = [r for r in self.cohorts if r['method'] in ('latest', 'graph')]
        self.assertEqual(len(original), len(baseline))
        for expected, actual in zip(original, baseline):
            for name in expected.keys() & actual.keys():
                self.assertEqual(expected[name], str(actual[name]))

    def test_demo_decisions(self):
        trials = {(r['layout'], r['seed'], r['updates']): r for r in self.records
                  if r['alpha'] == '0.6' and r['schedule'] == 'constant'}
        cases = [('8x9-center', 9701, 7500), ('8x9-center', 9708, 6000), ('8x9-gate', 9706, 7500)]
        with GOLDEN.with_name('decisions.csv').open(newline='') as file:
            rows = csv.DictReader(file)
            for layout, seed, k in cases:
                latest = trials[layout, seed, k]
                chosen = trials[layout, seed, latest['picks']['bounded_0']]
                fallback = latest['fallback']['bounded_0']
                expected = dict(layout=layout, seed=seed, updates=k, trace_sha256=latest['trace_sha256'],
                                latest_shortest=latest['shortest'], picked=chosen['updates'],
                                fallback=str(fallback).lower(), budget=0,
                                model_file='' if fallback else f'seed-{seed}.jls')
                for field in ('shortest', 'successes', 'actions', 'max_extra_steps', 'worst_row', 'worst_col'):
                    expected[field] = chosen[field]
                self.assertEqual(next(rows, None), {key: '' if value is None else str(value)
                                                    for key, value in expected.items()})
            self.assertIsNone(next(rows, None))

    def test_paired_coverage_and_retention(self):
        # Independent forward pass. Count losses directly from the selected model's
        # maximum detour, then find each seed's last failure on any layout.
        groups = paired_budgets(self.records)
        self.assertEqual(len(groups), 4 * 5 * 2 * 19)
        index = {(r['layout'], r['seed'], r['alpha'], r['schedule'], r['updates']): r
                 for r in self.records}
        for config, iterator in itertools.groupby(groups, lambda g: (
                g['alpha'], g['schedule'], g['method'], g['criterion'])):
            alpha, schedule, method, criterion = config
            series = list(iterator)
            self.assertEqual([g['base_updates'] for g in series], list(range(600, 2401, 100)))
            last_loss = dict.fromkeys(range(9700, 9712), 0)
            for group in series:
                base = group['base_updates']
                for layout in LAYOUTS:
                    losses = 0
                    for seed in last_loss:
                        trial = layout, seed, alpha, schedule
                        row = index[(*trial, base * setup(layout)[-1])]
                        extra = index[(*trial, row['picks'][method])]['max_extra_steps']
                        if extra is None or (criterion == 'shortest' and extra > 0):
                            last_loss[seed] = base
                            losses += 1
                    self.assertEqual(group[layout], 12 - losses)
                current = [s for s, loss in last_loss.items() if loss < base]
                self.assertEqual((group['joint'], group['joint_seeds']),
                                 (len(current), ' '.join(map(str, current))))
            for group in series:
                retained = [s for s, loss in last_loss.items() if loss < group['base_updates']]
                self.assertEqual((group['retained'], group['retained_seeds']),
                                 (len(retained), ' '.join(map(str, retained))))

    def test_invalid_paired_checkpoints(self):
        row = self.records[0]
        with self.assertRaisesRegex(ValueError, 'duplicate paired'):
            paired_budgets([*self.records, row])
        with self.assertRaisesRegex(ValueError, 'incomplete paired'):
            paired_budgets(self.records[1:])
        future = dict(row, picks=dict(row['picks'], latest=row['updates'] + 100))
        with self.assertRaisesRegex(ValueError, 'invalid paired pick'):
            paired_budgets([future, *self.records[1:]])

    def test_report_and_optional_julia_replay(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'budget'
            write_report(output, self.records, self.cohorts)
            self.assertEqual((output / 'cohorts.csv').read_bytes(), GOLDEN.read_bytes())
            with (output / 'paired.csv').open(newline='') as stream:
                paired = list(csv.DictReader(stream))
            self.assertEqual(len(paired), 760)
            latest = [g for g in paired if (g['alpha'], g['schedule'], g['method'], g['criterion'])
                      == ('0.6', 'step', 'latest', 'shortest')]
            self.assertEqual(next(g['base_updates'] for g in latest if g['joint'] == '12'), '1100')
            self.assertEqual(next(g['base_updates'] for g in latest if g['retained'] == '12'), '2400')
            with self.assertRaisesRegex(ValueError, 'new output'):
                write_report(output, self.records, self.cohorts)
            path = output / 'checkpoints.csv'
            with path.open(newline='') as file:
                rows = csv.DictReader(file)
                for original in self.records:
                    parsed = next(rows, None)
                    self.assertIsNotNone(parsed)
                    value = original['max_extra_steps']
                    self.assertEqual(parsed['max_extra_steps'], '' if value is None else str(value))
                    for method, pick in original['picks'].items():
                        self.assertEqual(int(parsed[method + '_pick']), pick)
                        self.assertEqual(int(parsed[method + '_fallback']), int(original['fallback'][method]))
                self.assertIsNone(next(rows, None))
            if JULIA:
                def replay():
                    return subprocess.run([JULIA, '--startup-file=no', str(ROOT / 'examples/check_gridworld_budget.jl'),
                                           str(ARCHIVE), str(path)], stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True)

                result = replay()
                self.assertEqual(result.returncode, 0, result.stdout)
                # A mistyped header must not silently remove one budget from verification.
                path.write_bytes(path.read_bytes().replace(b'bounded_2_pick', b'bounded_2_pik', 1))
                broken = replay()
                self.assertNotEqual(broken.returncode, 0)
                self.assertIn('unexpected budget report columns', broken.stdout)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--julia')
    args, remaining = parser.parse_known_args()
    JULIA = args.julia
    unittest.main(argv=[sys.argv[0], *remaining])
