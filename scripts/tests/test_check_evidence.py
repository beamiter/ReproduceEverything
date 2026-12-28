"""Exercise the offline input and archived-log checks without invoking Julia."""

import contextlib
import importlib.util
import io
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('offline_evidence', SCRIPTS / 'check_all.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
JULIA = 'JULIAFUN_TEST_TOTALS passed=9 failed=0 errors=0 broken=0\n'
PYTHON = 'Ran 2 tests in 0.1s\n\nOK\n'


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name).resolve()
        self.checkout = self.root / 'first'
        scripts = self.checkout / 'scripts'
        scripts.mkdir(parents=True)
        for name in ('check_all.py', 'check_report.py'):
            shutil.copy(SCRIPTS / name, scripts / name)
        self.source = self.checkout / 'model.jl'
        self.source.write_text('x = 1\n')
        self.lock = self.checkout / 'Manifest-v1.12.toml'
        self.lock.write_text('julia_version = "1.12.6"\n')
        self.number = 0

    def run_fixtures(self, names=('core', 'inventory'), jobs=1, change=False,
                     spec=None, balance_from=None):
        self.number += 1
        out = self.root / f'run{self.number}'
        rows = []
        for name in names:
            sample = PYTHON if name in runner._PYTHON_SUITES else JULIA
            program = 'print(' + repr(sample) + ')'
            if change and name == 'core':
                program += '; from pathlib import Path; Path("model.jl").write_text("x = 2")'
            rows.append((name, [sys.executable, '-c', program]))
        plan = None
        if spec is not None:
            rows, plan = runner.shard_commands(rows, spec, balance_from)
        with patch.object(runner, 'ROOT', self.checkout), contextlib.redirect_stdout(io.StringIO()):
            code = runner.run_matrix(rows, out, dict(os.environ), 10, full_run=False,
                                     jobs=jobs, shard=plan)
        self.assertEqual(code, 0)
        return out

    def read(self, *args, code=0, checkout=None):
        script = (checkout or self.checkout) / 'scripts' / 'check_report.py'
        result = subprocess.run([sys.executable, str(script), '--json', *args],
                                cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        return json.loads(result.stdout)

    def test_serial_parallel_and_relocated_reports(self):
        serial = self.run_fixtures(('core',))
        parallel = self.run_fixtures(('runner', 'inventory'), jobs=2)
        archive = self.root / 'copied'
        parallel.rename(archive)
        moved = self.root / 'second'
        shutil.copytree(self.checkout, moved)
        (moved / 'model.jl').touch()
        (moved / '.upgrade_loop').mkdir()
        (moved / '.upgrade_loop' / 'summary.py').write_text('changed')
        report = self.read('--current', serial, archive, checkout=moved)
        self.assertEqual(report['test_counts']['passed'], 11)
        self.assertTrue(report['verification']['verified'])
        self.assertFalse(report['full_run'])
        self.assertEqual(report['verification']['logs']['verified'], ['core', 'runner', 'inventory'])
        first, second = report['verification']['sources']
        self.assertEqual(first['sha256'], second['sha256'])
        self.assertEqual(len(first['sha256']), 64)
        self.assertEqual(self.read('--verify', archive)['verification']['inputs'], 'matched')

    def test_replaced_and_missing_logs_do_not_contribute(self):
        out = self.run_fixtures()
        (out / 'core.log').write_text(JULIA.replace('passed=9', 'passed=900'))
        (out / 'inventory.log').unlink()
        report = self.read(out, code=1)
        self.assertEqual(report['verification']['logs'], {'changed': ['core'], 'missing': ['inventory']})
        self.assertEqual(report['test_counts']['passed'], 0)
        self.assertEqual(report['test_counts']['unavailable'], ['core'])
        fresh = self.run_fixtures(('core',))
        self.assertEqual(self.read(out, fresh, code=1)['test_counts']['passed'], 9)
        inventory = self.run_fixtures(('inventory',))
        self.assertTrue(self.read('--verify', out, fresh, inventory)['verification']['verified'])

    def test_robotics_profile_requires_all_suites_across_reports(self):
        first = self.run_fixtures(('unitree', 'motion', 'robotics_lab', 'inventory'))
        second = self.run_fixtures(('rpl', 'supervisualmimic', 'holosoma', 'mimicnow'))
        policies = self.run_fixtures(('act', 'pusht', 'tdmpc2', 'playground', 'policy_audit'))
        self.assertTrue(self.read('--current', '--require-profile', 'policies', policies)['coverage']['profile']['complete'])
        flags = ('--current', '--require-profile', 'robotics')
        partial = self.read(*flags, first, policies, code=1)
        self.assertEqual(partial['coverage']['profile']['missing'], ['holosoma', 'mimicnow', 'rpl', 'supervisualmimic'])
        merged = self.read(*flags, first, second, policies)
        self.assertTrue(merged['coverage']['profile']['complete'])
        self.assertFalse(merged['coverage']['complete'])
        self.assertEqual(merged['test_counts']['passed'], 94)
        (second / 'rpl.log').unlink()
        self.assertEqual(self.read(*flags, first, second, policies, code=1)['verification']['logs']['missing'], ['rpl'])

    def test_robotics_inputs_include_fixtures_but_exclude_external_assets(self):
        inputs = ['unitree/models/g1.pt', 'unitree/models/h1.pt', 'unitree/models/h1_2.pt',
                  'holosoma/test/golden.json', 'holosoma/models/loco/g1_29dof/ppo_g1_29dof.onnx',
                  'mimicnow/data/links.txt', 'mimicnow/data/assets.sha256', 'mimicnow/data/g1_ppo.npy',
                  'unitree/test/data/reference.zip', 'unitree/examples/turns.json',
                  'supervisualmimic/results/balance/gait.json',
                  'supervisualmimic/results/balance/timing.json',
                  'supervisualmimic/results/balance/restart-timing.json', 'rpl/src/lib/source.jl',
                  'examples/robotics_lab.html', 'unitree/results/turns.json',
                  'rpl/results/stones/crossing/teachers-backward.json', 'playground/assets.tsv',
                  'playground/assets/onnx/g1_policy.onnx', 'playground/test/reference.json',
                  'pusht/test/geometry.json', 'pusht/results/trajectories.zip', 'act/test/lerobot.zip',
                  'act/results/handoff/policy.zip', 'act/results/handoff/trajectories.zip',
                  'tdmpc2/test/reference.json', 'tdmpc2/results/scratch/td/gait.tdm',
                  'tdmpc2/results/scratch/trained.walk', 'tdmpc2/results/scratch/td/fresh.json']
        external = [f'{package}/{folder}/external.xml'
                    for package in ('unitree', 'rpl', 'supervisualmimic', 'holosoma', 'mimicnow', 'pusht', 'act', 'tdmpc2')
                    for folder in ('assets', 'runs', 'lib')]
        external += ['playground/assets/scene.xml', 'playground/assets/mujoco/model.xml',
                     'playground/traces/generated.py']
        for name in inputs + external:
            path = self.checkout / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture')
        out = self.run_fixtures(('unitree',))
        tracked = json.loads((out / 'summary.json').read_text())['inputs']['files']
        self.assertTrue(set(inputs) <= set(tracked))
        self.assertFalse(set(external) & set(tracked))
        (self.checkout / inputs[0]).write_text('other weights')
        self.assertEqual(self.retry(out, '--list'), ['unitree'])
        changed = self.read('--current', out, code=1)['verification']['sources'][0]
        self.assertEqual(changed['different_files'], inputs[:1])

    def test_old_reports_are_readable_but_unverified(self):
        out = self.run_fixtures()
        summary = out / 'summary.json'
        raw = json.loads(summary.read_text())
        raw.pop('inputs')
        for row in raw['results']:
            row.pop('log_sha256')
        summary.write_text(json.dumps(raw))
        self.assertEqual(self.read(out)['test_counts']['passed'], 9)
        self.assertEqual(self.read(out, '--verify', code=1)['verification']['inputs'], 'unrecorded')
        self.assertFalse(self.read(out, '--current', code=1)['verification']['verified'])

    def test_manifest_and_code_changes_are_distinct_from_log_integrity(self):
        old = self.run_fixtures(('core',))
        self.lock.write_text('julia_version = "1.12.7"\n')
        new = self.run_fixtures(('runner',))
        self.assertTrue(self.read(old, '--verify')['verification']['verified'])
        check = self.read(old, '--current', code=1)['verification']
        self.assertEqual(check['inputs'], 'different')
        self.assertEqual(check['sources'][0]['different_files'], [self.lock.name])
        self.assertEqual(self.read(old, new)['verification']['inputs'], 'mixed')
        self.assertFalse(self.read('--verify', old, new, code=1)['verification']['verified'])
        latest = self.run_fixtures(('core',))
        merged = self.read('--current', old, new, latest)
        self.assertEqual([r['source'] for r in merged['verification']['sources']], [2, 3])
        self.source.unlink()
        (self.checkout / 'replacement.py').write_text('x = 1')
        check = self.read(latest, '--current', code=1)['verification']
        self.assertEqual(check['sources'][0]['different_files'], ['model.jl', 'replacement.py'])

    def test_drift_while_running_survives_relocation(self):
        for jobs in (1, 2):
            self.source.write_text('x = 1')
            run = self.run_fixtures(jobs=jobs, change=True)
            report = self.read(run, '--verify', code=1)
            self.assertEqual(report['verification']['inputs'], 'changed')
            self.assertEqual(report['verification']['sources'][0]['changed_during_run'], ['model.jl'])
            self.assertTrue(report['complete'])
            self.assertEqual(report['status'], 'passed')

    def test_malformed_checksum_or_metadata(self):
        out = self.run_fixtures()
        summary = out / 'summary.json'
        saved = summary.read_text()
        for bad in ('files', 'changed', 'log'):
            raw = json.loads(saved)
            if bad == 'files':
                raw['inputs']['files']['model.jl'] = 'f' * 64
            elif bad == 'changed':
                raw['inputs']['changed'] = [42]
            else:
                raw['results'][0]['log_sha256'] = ''
            summary.write_text(json.dumps(raw))
            check = self.read(out, code=1)
            self.assertFalse(check['verification']['verified'])
            if bad == 'log':
                self.assertEqual(check['test_counts']['passed'], 0)
            else:
                self.assertEqual(check['verification']['inputs'], 'invalid')

    def test_later_suite_cannot_replace_completed_log(self):
        out = self.root / 'race'
        modified = JULIA.replace('passed=9', 'passed=100')
        mutation = f'from pathlib import Path;Path({str(out/"core.log")!r}).write_text({modified!r})'
        rows = [('core', [sys.executable, '-c', f'print({JULIA!r})']),
                ('inventory', [sys.executable, '-c', mutation])]
        with patch.object(runner, 'ROOT', self.checkout), contextlib.redirect_stdout(io.StringIO()):
            code = runner.run_matrix(rows, out, dict(os.environ), 10, full_run=False)
        saved = json.loads((out / 'summary.json').read_text())
        self.assertEqual(code, 1)
        self.assertEqual(saved['results'][0]['status'], 'log_error')
        self.assertEqual(saved['test_counts']['passed'], 0)
        self.assertEqual(self.read(out, code=1)['verification']['logs']['changed'], ['core'])

    def test_input_read_failure_does_not_block_other_diagnostics(self):
        with patch.object(runner, 'source_snapshot', return_value={
                'profile': runner.INPUT_PROFILE, 'error': 'PermissionError'}):
            out = self.run_fixtures()
        ordinary = self.read(out)
        self.assertEqual(ordinary['test_counts']['passed'], 9)
        self.assertEqual(ordinary['verification']['inputs'], 'unavailable')
        self.assertFalse(self.read(out, '--verify', code=1)['verification']['verified'])

    def test_identical_manifest_fallback_is_portable(self):
        baseline = runner.source_snapshot(self.checkout)
        fallback = self.checkout / 'Manifest.toml'
        shutil.copyfile(self.lock, fallback)
        same = runner.source_snapshot(self.checkout)
        self.assertEqual(same['duplicate_manifests'], ['Manifest.toml'])
        self.assertEqual(same['files'], baseline['files'])
        self.assertEqual(same['sha256'], baseline['sha256'])
        fallback.write_text('julia_version = "1.12.7"')
        changed = runner.source_snapshot(self.checkout)
        self.assertNotEqual(changed['sha256'], baseline['sha256'])
        self.assertIn('Manifest.toml', changed['files'])
        fallback.unlink()
        subdir = self.checkout / 'another'
        subdir.mkdir()
        shutil.copyfile(self.lock, subdir / 'Manifest.toml')
        elsewhere = runner.source_snapshot(self.checkout)
        self.assertNotEqual(elsewhere['sha256'], baseline['sha256'])
        self.assertIn('another/Manifest.toml', elsewhere['files'])

    def test_html_template_is_an_input_but_exports_are_not(self):
        examples = self.checkout / 'examples'
        examples.mkdir()
        for name in ('motion_lab.html', 'drive_lab.html', 'gridworld_stability.html', 'gridworld_scale.html',
                     'gridworld_refresh.html', 'gridworld_transfer.html', 'gridworld_budget.html'):
            template = examples / name
            template.write_text('<div>template</div>')
            before = runner.source_snapshot(self.checkout)
            (examples / 'output.html').write_text('<div>report</div>')
            self.assertEqual(before, runner.source_snapshot(self.checkout))
            template.write_text('<div>updated template</div>')
            after = runner.source_snapshot(self.checkout)
            self.assertEqual(runner.changed_files(before['files'], after['files']), ['examples/' + name])

    def retry(self, source, *args, code=0):
        result = subprocess.run([sys.executable, str(self.checkout / 'scripts/check_all.py'),
                                 '--retry-from', str(source), *args], cwd=self.root,
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        return result.stdout.splitlines()

    def test_retry_recounts_local_logs_and_never_replays_stored_commands(self):
        out = self.run_fixtures(('inventory', 'runner', 'core', 'drive_lab', 'motion_lab', 'ankle'))
        original = out / 'summary.json'
        data = json.loads(original.read_text())
        # Do not trust saved log paths or counts, even when a digest matches.
        (out / 'inventory.log').unlink()
        (out / 'core.log').write_text(JULIA * 2)
        data['results'][2]['log_sha256'] = runner.file_sha256(out / 'core.log')
        (out / 'motion_lab.log').write_text(JULIA.replace('passed=9', 'passed=19'))
        data['results'][1].pop('log_sha256')
        data['results'][3].update(status='failed', exit=3)
        for row in data['results']:
            row.update(command=['never-run-me'], log=str(out / 'ankle.log'))
        original.write_text(json.dumps(data))
        expected = ['core', 'motion_lab', 'drive_lab', 'runner', 'inventory']
        self.assertEqual(self.retry(original, '--list'), expected)
        with patch.object(runner, 'ROOT', self.checkout), \
                patch.object(runner, 'run_matrix', return_value=0) as matrix:
            runner.main(['--retry-from', str(out), '--output', str(self.root / 'new'),
                         '--julia', '/fresh/julia'])
            self.assertEqual(matrix.call_args.args[0], runner.select_commands(
                runner.commands('/fresh/julia'), ','.join(expected)))
            self.assertFalse(matrix.call_args.kwargs['full_run'])
        self.assertEqual(json.loads(original.read_text()), data)

    def test_retry_nothing_to_do_never_creates_empty_report(self):
        out = self.run_fixtures()
        self.assertEqual(self.retry(out, '--list'), [])
        target = self.root / 'empty'
        self.retry(out, '--output', str(target))
        self.assertFalse(target.exists())

    def test_merged_retry_runs_only_stale_retained_rows_then_verifies_in_order(self):
        # The generated command can run this one fixture without Julia.
        examples = self.checkout / 'examples'
        examples.mkdir()
        (examples / 'test_robotics_lab.py').write_text('print(' + repr(PYTHON) + ')')
        old = self.run_fixtures(('robotics_lab', 'core'))
        self.source.write_text('x = 2')
        recent = self.run_fixtures(('core', 'inventory'))
        output = "new report's dir"
        options = ['--plan-retry', os.path.join('missing', '..', output), old.name, recent.name]
        merged = self.read(*options, code=1)
        self.assertTrue(merged['verification']['current'])
        plan = merged['retry']
        self.assertEqual(plan['reasons'], {'robotics_lab': ['inputs_different']})
        self.assertEqual(plan['suites'], ['robotics_lab'])
        self.assertEqual(plan['run'][-1], str(self.root / output))
        self.assertFalse((self.root / output).exists())
        self.assertEqual(plan['verify'][-3:], [str(old), str(recent), str(self.root / output)])
        printed = subprocess.run(
            [sys.executable, self.checkout/'scripts/check_report.py', *options],
            cwd=self.root, capture_output=True, text=True)
        self.assertEqual(printed.returncode, 1)
        for line, key in zip(printed.stdout.splitlines()[-2:], ('run', 'verify')):
            self.assertEqual(shlex.split(line), plan[key])
        subprocess.run([sys.executable, *plan['run'][1:]], cwd=self.checkout,
                       check=True, stdout=subprocess.DEVNULL)
        result = json.loads(subprocess.check_output([sys.executable, *plan['verify'][1:], '--json'],
                                                   cwd=self.checkout))
        self.assertTrue(result['verification']['verified'])
        self.assertEqual({r['suite']: r['source'] for r in result['results']},
                         {'core': 2, 'inventory': 2, 'robotics_lab': 3})
        done = self.read('--plan-retry', 'next', old, recent, output)['retry']
        self.assertEqual(done['suites'], [])
        self.assertIsNone(done['run'])
        self.assertIsNone(done['verify'])

    def test_retry_plan_matches_runner_then_unions_required_coverage(self):
        prior = self.run_fixtures(('runner', 'core', 'act', 'pusht', 'inventory'))
        path = prior / 'summary.json'
        raw = json.loads(path.read_text())
        (prior / 'core.log').write_text(JULIA * 2)
        raw['results'][1]['log_sha256'] = runner.file_sha256(prior / 'core.log')
        raw['results'][2].update(status='timeout', exit=None, command=['never-run-me'])
        (prior / 'inventory.log').unlink()
        path.write_text(json.dumps(raw))
        args = ('--plan-retry', 'new', prior)
        plan = self.read(*args, code=1)['retry']
        self.assertEqual(plan['suites'], self.retry(prior, '--list'))
        self.assertEqual(plan['reasons']['core'], ['counts_unavailable'])
        self.assertEqual(plan['reasons']['inventory'], ['log_missing'])
        self.assertIn('not_passed', plan['reasons']['act'])
        self.assertNotIn('never-run-me', str(plan))
        profile = self.read(*args, '--require-profile', 'policies', code=1)['retry']
        self.assertEqual(set(profile['suites']), set(plan['suites']) | {'tdmpc2', 'playground', 'policy_audit'})
        self.assertEqual(profile['reasons']['tdmpc2'], ['not_selected'])
        self.assertIn('--require-profile', profile['verify'])
        full = self.read(*args, '--require-all', code=1)['retry']
        self.assertTrue(full['require_all'])
        self.assertFalse(full['confirm_recovered'])
        self.assertFalse(profile['require_all'])
        self.assertIn('--require-all', full['verify'])
        self.assertEqual(full['suites'], [name for name, _ in runner.commands('julia')
                                          if name not in ('pusht', 'runner')])

    def test_confirmation_needs_two_independent_passes_on_the_same_inputs(self):
        first, second, third = [self.run_fixtures(('core',)) for _ in range(3)]
        for i, run in enumerate((first, second, third), 1):
            path = run / 'summary.json'
            raw = json.loads(path.read_text())
            raw['results'][0]['seconds'] = i
            if i == 1:
                raw['results'][0].update(status='failed', exit=1)
                raw.update(status='failed')
            path.write_text(json.dumps(raw))
        args = ('--plan-retry', 'new', first, second)
        self.assertEqual(self.read(*args)['retry']['suites'], [])
        confirm = ('--confirm-recovered', *args)
        self.assertEqual(self.read(*confirm)['retry']['reasons'], {'core': ['confirm_recovered']})
        self.assertEqual(self.read(*confirm, second)['retry']['suites'], ['core'])
        done = self.read(*confirm, third)['retry']
        self.assertEqual(done['suites'], [])
        self.assertTrue(done['confirm_recovered'])
        self.assertIsNone(done['verify'])
        self.source.write_text('x = 3')
        changed = self.run_fixtures(('core',))
        self.assertEqual(self.read(*confirm, changed)['retry']['suites'], [])

    def test_retry_plan_rejects_incompatible_flags_and_invalid_destinations(self):
        prior = self.run_fixtures(('core',))
        (prior / 'core.log').unlink()
        obsolete = self.run_fixtures(('obsolete',))
        for args in (('--confirm-recovered', prior), ('--plan-retry', 'new', '--require-shards', prior),
                     ('--plan-retry', 'new', obsolete), ('--plan-retry', prior, prior),
                     ('--plan-retry', self.root / 'absent' / '..' / prior.name, prior),
                     ('--plan-retry', self.source / 'file', prior)):
            result = subprocess.run([sys.executable, self.checkout/'scripts/check_report.py', *args],
                                    cwd=self.root, text=True, capture_output=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn('Traceback', result.stderr)
            self.assertFalse(result.stdout)

    def test_empty_retry_still_validates_shard_number(self):
        out = self.run_fixtures()
        target = self.root / 'empty'
        self.assertEqual(self.retry(out, '--shard', '3/4', '--list'), [])
        self.retry(out, '--shard', '3/4', '--balance-from', str(out), '--output', str(target))
        for spec in ('0/2', '3/2', '1/0', '1'):
            self.retry(out, '--shard', spec, '--output', str(target), code=2)
        (out / 'core.log').unlink()
        self.retry(out, '--shard', '1/2', '--output', str(target), code=2)
        self.assertFalse(target.exists())

    def test_interrupted_run_recovers_only_after_verified_retry(self):
        out = self.run_fixtures(('core', 'runner'))
        path = out / 'summary.json'
        data = json.loads(path.read_text())
        data.update(complete=False, status='interrupted')
        data['results'][1].update(status='interrupted', exit=None)
        data['selected'].append('inventory')  # selected but never started
        path.write_text(json.dumps(data))
        archive = out.rename(self.root / 'archive')
        self.assertEqual(self.retry(archive, '--list'), ['runner', 'inventory'])
        partial = self.run_fixtures(('runner',))
        self.assertFalse(self.read(archive, partial, code=1)['complete'])
        plan = self.read('--plan-retry', 'new', archive, partial, code=1)['retry']
        self.assertEqual(plan['suites'], ['inventory'])
        rest = self.run_fixtures(('inventory',))
        merged = self.read('--current', archive, partial, rest)
        self.assertTrue(merged['complete'])
        self.assertFalse(merged['full_run'])
        self.assertEqual(merged['test_counts']['passed'], 11)
        self.assertEqual([row['source'] for row in merged['results']], [1, 2, 3])
        (archive / 'core.log').unlink()
        self.assertFalse(self.read(archive, partial, rest, code=1)['complete'])
        self.assertEqual(self.retry(archive, '--list'), ['core', 'runner', 'inventory'])

    def test_retry_stale_unfinalized_or_unverified_run_keeps_all_selected(self):
        out = self.run_fixtures()
        path = out / 'summary.json'
        original = path.read_text()
        for mode in ('running', 'interrupted', 'drift', 'old'):
            data = json.loads(original)
            if mode == 'old':
                data.pop('inputs')
            elif mode == 'drift':
                data['inputs']['final_sha256'] = '0' * 64
            else:
                data.update(status=mode, complete=False)
            path.write_text(json.dumps(data))
            self.assertEqual(self.retry(out, '--list'), ['core', 'inventory'])
            self.assertEqual(self.read('--plan-retry', 'new', out, code=1)['retry']['suites'],
                             ['core', 'inventory'])
        path.write_text(original)
        self.source.write_text('x = 2')
        self.assertEqual(self.retry(out, '--list'), ['core', 'inventory'])

    def test_retry_rejects_obsolete_and_invalid_suites_before_launch(self):
        out = self.run_fixtures(('obsolete',))
        target = self.root / 'new'
        self.retry(out, '--output', str(target), code=2)
        path = out / 'summary.json'
        path.write_text(path.read_text().replace('obsolete', '../outside'))
        self.retry(path, '--output', str(target), code=2)
        self.assertFalse(target.exists())

    @unittest.skipUnless(os.name == 'posix', 'symlink support')
    def test_archived_log_symlink_cannot_supply_evidence(self):
        out = self.run_fixtures()
        log = out / 'core.log'
        displaced = log.rename(self.root / 'elsewhere.log')
        log.symlink_to(displaced)
        self.assertEqual(self.retry(out, '--list'), ['core'])
        self.assertEqual(self.read(out, code=1)['verification']['logs']['invalid'], ['core'])

    def test_require_all_uses_the_current_suite_list(self):
        names = [name for name, _ in runner.commands('julia')]
        first, second = self.run_fixtures(names[::2], jobs=4), self.run_fixtures(names[1::2], jobs=4)
        partial = self.read('--require-all', first, code=1)
        self.assertEqual(partial['coverage']['missing'], sorted(names[1::2]))
        full = self.read(first, second, '--require-all', '--current')
        self.assertTrue(full['coverage']['complete'])
        self.assertTrue(full['merged'])
        self.assertFalse(full['full_run'])
        extra = self.run_fixtures(('obsolete',))
        expanded = self.read(first, second, extra, '--require-all', code=1)
        self.assertEqual(expanded['coverage']['unexpected'], ['obsolete'])

    def test_balanced_shards_merge_and_verify_without_timing_source(self):
        names = ['core', 'embedding', 'diffusion', 'drive_lab', 'runner']
        prior = self.run_fixtures(names)
        summary = prior / 'summary.json'
        data = json.loads(summary.read_text())
        for row, weight in zip(data['results'], [11, 9, 2, 1, 1]):
            row.update(seconds=weight, command=['never-run-me'], log='/ignore-me')
        summary.write_text(json.dumps(data))
        first = self.run_fixtures(names, spec='1/2', balance_from=prior)
        second = self.run_fixtures(names, spec='2/2', balance_from=summary, jobs=2)
        summary.unlink()
        self.assertEqual(self.read(first)['selected'], ['core', 'drive_lab'])
        self.assertEqual(self.read(second)['selected'], ['embedding', 'diffusion', 'runner'])
        merged = self.read('--current', '--require-shards', second, first)
        self.assertTrue(merged['shards']['complete'])
        self.assertFalse(merged['full_run'])
        self.assertFalse(merged['coverage']['complete'])
        self.assertEqual(merged['test_counts']['passed'], 38)
        (second / 'runner.log').unlink()
        self.assertEqual(self.retry(second, '--list'), ['runner'])
        damaged = self.read('--current', '--require-shards', first, second, code=1)
        self.assertFalse(damaged['verification']['verified'])

    def test_invalid_prior_timings_do_not_create_output(self):
        prior = self.run_fixtures()
        summary = prior / 'summary.json'
        raw = json.loads(summary.read_text())
        output = self.root / 'bad'
        for value in (None, True, '0.4', -1, 0, float('inf'), float('nan')):
            raw['results'][0]['seconds'] = value
            summary.write_text(json.dumps(raw))
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                runner.main(['--balance-from', str(prior), '--only', 'core,inventory',
                             '--shard', '1/2', '--output', str(output)])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output.exists())
        raw['results'][0].update(status='failed', seconds=1.0, exit=2)
        summary.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, 'passing'):
            runner.shard_commands([('core', [])], '1/1', prior)
        with self.assertRaisesRegex(ValueError, 'passing'):
            runner.shard_commands([('runner', [])], '1/1', prior)

    def test_shard_coverage_requires_one_report_per_index_and_one_plan(self):
        first = self.run_fixtures(spec='1/2')
        second = self.run_fixtures(spec='2/2')
        regular = self.run_fixtures()
        other = self.run_fixtures(('core', 'runner'), spec='2/2')
        for sources in ((first,), (first, first, second), (first, other), (first, second, regular)):
            report = self.read('--require-shards', *sources, code=1)
            self.assertFalse(report['shards']['complete'])
        self.read('--require-shards', regular, code=1)
        # Normal merging still accepts a targeted, unsharded retest.
        self.assertFalse(self.read(first, second, regular)['shards']['consistent'])
        summary = first / 'summary.json'
        raw = json.loads(summary.read_text())
        for index in (True, 0, 2):
            raw['shard']['index'] = index
            summary.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                runner.load_report(first)


if __name__ == '__main__':
    unittest.main()
