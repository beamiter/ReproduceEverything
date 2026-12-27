"""Local Git selection and checkout-based report coverage, without Julia."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which('git'), 'the optional change selection needs Git')
class ChangeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Never let a hook's GIT_DIR / index or a user's default hooks affect
        # the real repository when committing these synthetic fixtures.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        self.env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)
        self.repo = self.root / 'checkout'
        (self.repo / 'scripts').mkdir(parents=True)
        for name in ('check_all.py', 'check_changes.py', 'check_report.py'):
            shutil.copy(SCRIPTS / name, self.repo / 'scripts')
        self.write('scripts/tests/test_fixture.py',
                   'import unittest\nclass Fixture(unittest.TestCase):\n    def test_ok(self): pass\n')
        self.write('core/src/old.jl')
        self.write('diffusion/old.jl')
        self.write('.gitignore', 'ignored.py\n')
        self.git('init', '-q')
        self.commit()

    def write(self, name, data='fixture'):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding='utf-8')

    def git(self, *args):
        subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                        '-c', f'core.hooksPath={self.root / "empty-hooks"}', *args],
                       cwd=self.repo, env=self.env, check=True)

    def commit(self):
        self.git('add', '.')
        self.git('commit', '-qm', 'fixture')

    def cli(self, *args, code=0, script='check_all.py'):
        result = subprocess.run([sys.executable, str(self.repo / 'scripts' / script), *args],
                                cwd=self.root, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stdout

    def selected(self, *args, revision='HEAD'):
        return self.cli('--changed-since', revision, '--list', *args).splitlines()

    def test_selection_ignores_an_inherited_repository_and_index(self):
        self.write('scripts/apex_supervisor.py')
        self.env.update(GIT_DIR=str(self.root / 'foreign.git'), GIT_WORK_TREE=str(self.root),
                        GIT_INDEX_FILE=str(self.root / 'foreign-index'))
        self.assertEqual(self.selected(), ['runner'])

    def test_gridworld_viewer_checks_select_the_shared_experiments(self):
        for topic in ('stability', 'scale', 'refresh', 'transfer', 'budget'):
            self.write(f'examples/check_{topic}_viewer.py')
        self.assertEqual(set(self.selected()), {'gridworld_stability', 'gridworld_scale', 'gridworld_refresh',
                                                'checkpoint_selection', 'gridworld_transfer',
                                                'gridworld_picker', 'gridworld_budget'})
        self.write('examples/check_unknown_viewer.py')
        self.assertEqual(self.selected(), self.cli('--list').splitlines())

    def test_clean_and_excluded_paths_do_not_run_any_suite(self):
        self.assertEqual(self.selected(), [])
        for path in ('README.md', 'ignored.py', 'report.html', '.venv/file.py', 'motion/runs/local.jl',
                     'playground/assets/local.py', 'unitree/assets/local.py', 'act/lib/cache.jl'):
            self.write(path)
        self.assertEqual(self.selected(), [])
        output = self.root / 'empty'
        self.cli('--changed-since', 'HEAD', '--output', output)
        self.assertFalse(output.exists())
        self.write('docs/NOTEBOOKS.md')
        self.assertEqual(self.selected(), ['inventory'])
        self.assertEqual(self.selected('--profile', 'policies'), [])

    def test_staged_rename_deletion_and_untracked_file_both_sides(self):
        new = 'motion/src/new name.jl' if os.name == 'nt' else 'motion/src/new\nname.jl'
        (self.repo / 'motion/src').mkdir(parents=True)
        self.git('mv', 'core/src/old.jl', new)
        (self.repo / 'diffusion/old.jl').unlink()
        self.write('unitree/models/g1.pt')
        suites = self.selected()
        self.assertTrue({'core_example', 'motion', 'supervisualmimic', 'diffusion', 'flow_consistency',
                         'unitree', 'robotics_lab'} <= set(suites))
        self.assertNotIn('full_e2e', suites)
        self.assertEqual(suites, [s for s in self.cli('--list').splitlines() if s in suites])
        profile = self.selected('--profile', 'portable')
        self.assertEqual(profile, [s for s in self.cli('--profile', 'portable', '--list').splitlines()
                                   if s in suites])
        for i in (1, 2):
            self.assertEqual(self.selected('--profile', 'portable', '--shard', f'{i}/2'), profile[i-1::2])

    def test_shared_dependencies_and_project_closure(self):
        for path, required in (
            ('shared/flow_steps.jl', {'exp', 'diffusion', 'flow_consistency', 'adaptive_flow',
                                      'motion_replay', 'drive_lab'}),
            ('shared/returns.jl', {'rl', 'gridworld_replay', 'exp', 'runner', 'rollout_consistency'}),
            ('embedding/embedding_final.jl', {'embedding', 'diffusion', 'drive_lab', 'flow_consistency'}),
            ('traj/traj_final.jl', {'traj', 'motion_lab', 'motion_replay', 'planned_ankle', 'drive_lab'}),
            ('examples/lab_export.jl', {'drive_lab', 'motion_lab', 'motion_replay'}),
            ('desktop_visual/src/display.jl', {'desktop_visual', 'waterlily', 'waterlily_lifecycle'}),
            ('examples/test_apex_restart.jl', {'rl', 'runner'}),
        ):
            with self.subTest(path=path):
                self.write(path)
                suites = self.selected()
                self.assertTrue(required | {'core', 'inventory'} <= set(suites))
                self.assertNotIn('python', suites)
                (self.repo / path).unlink()
        self.write('playground/assets/onnx/policy.onnx')
        self.assertEqual(self.selected(), ['playground', 'policy_audit'])
        self.write('new/shared.jl')
        self.assertEqual(self.selected(), self.cli('--list').splitlines())

    def test_published_replay_examples_are_test_inputs(self):
        for path, expected in (
            ('evidence/drive-lab/manual.csv', ['drive_lab']),
            ('examples/replay_drive.jl', ['core', 'drive_lab', 'inventory']),
            ('evidence/rl-apex/updates.txt', ['runner']),
            *((f'evidence/rl-apex/review/{name}.json', ['runner'])
              for name in ('boundary', 'boundary-prefix', 'stall', 'stall-prefix')),
        ):
            with self.subTest(path=path):
                self.write(path)
                self.assertEqual(self.selected(), expected)
                (self.repo / path).unlink()

    def test_report_recomputes_coverage_and_requires_current_logs_and_inputs(self):
        self.write('rpl/examples/gamepad.json')
        self.commit()
        self.write('evidence/rl-apex/training.txt')
        self.write('scripts/apex_supervisor.py')
        out = self.root / 'report'
        self.cli('--changed-since', 'HEAD', '--output', out)
        raw = json.loads((out / 'summary.json').read_text())
        self.assertEqual(raw['selected'], ['runner'])
        self.assertEqual(raw['changes']['suites'], ['runner'])
        self.assertEqual(raw['changes']['files'], ['evidence/rl-apex/training.txt', 'scripts/apex_supervisor.py'])
        self.assertTrue(set(raw['changes']['files']) <= raw['inputs']['files'].keys())

        def report(revision='HEAD', *args, code=0):
            return json.loads(self.cli('--json', '--require-changed-since', revision, *args, out,
                                       script='check_report.py', code=code))

        same = report()
        self.assertTrue(same['verification']['current'])
        self.assertTrue(same['coverage']['changes']['complete'])
        self.assertEqual(same['coverage']['changes']['base'], raw['changes']['base'])
        # Earlier base selects more suites even when archived metadata claims none.
        raw['changes']['suites'] = []
        (out / 'summary.json').write_text(json.dumps(raw))
        before = report('HEAD~', code=1)
        self.assertEqual(before['coverage']['changes']['missing'], ['rpl', 'robotics_lab'])
        portable = report('HEAD~', '--changed-profile', 'portable', '--plan-retry', 'retry', code=1)
        self.assertEqual(portable['coverage']['changes']['missing'], ['robotics_lab'])
        plan = portable['retry']
        self.assertEqual(plan['reasons'], {'robotics_lab': ['not_selected']})
        self.assertEqual(plan['verify'][4:8], ['--require-changed-since', before['coverage']['changes']['base'],
                                               '--changed-profile', 'portable'])
        self.assertNotIn('HEAD~', plan['verify'])
        self.write('evidence/rl-apex/training.txt', 'changed')
        self.assertEqual(report(code=1)['verification']['inputs'], 'different')
        self.write('evidence/rl-apex/training.txt')
        (out / 'runner.log').write_text('changed')
        self.assertEqual(report(code=1)['verification']['logs'], {'changed': ['runner']})

    def test_invalid_revision_and_incompatible_options_fail_before_running(self):
        out = self.root / 'invalid'
        for args in (['--changed-since', 'no-such-revision'], ['--changed-since=--help'],
                     ['--changed-since', 'HEAD', '--retry-from', 'old'],
                     ['--changed-since', 'HEAD', '--only', 'runner']):
            with self.subTest(args=args):
                self.cli(*args, '--output', out, code=2)
                self.assertFalse(out.exists())
        self.cli('--changed-profile', 'portable', out, script='check_report.py', code=2)


if __name__ == '__main__':
    unittest.main()
