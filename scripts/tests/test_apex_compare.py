"""Compare detached, internally valid review files and exercise disagreements."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .test_apex_bundle import encode
else:
    from test_apex_bundle import encode


SCRIPT = Path(__file__).resolve().parents[1] / 'apex_compare.py'
ARCHIVE = SCRIPT.parents[1] / 'evidence/rl-apex'


def joined(lines):
    return ''.join(line + '\n' for line in lines).encode('ascii')


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [f'update={i} sha256={i:064x}' for i in range(1, 257)]
        self.rows += ['seed=941 discount=0.9 delayed_eps_0.1=89/128 delayed_eps_0.8=62/128 '
                      'max_lag=48 Q_now=0.5 Q_later=0.81 greedy=2 max_error=0.0',
                      'complete updates=256 inserted=768 sampled=8192 updated=8192 stale=0 sha256=' + 'b' * 64]
        self.reference = self.root / 'reference'
        self.reference.write_bytes(joined(self.rows))

    def bundle(self, name, stop, *, finish=False, changes=None):
        rows = self.rows.copy()
        for number, line in (changes or {}).items():
            rows[number - 1] = line
        # Stall before the next checkpoint can be published.
        saved = min(12, max(0, stop - 1) // 64 * 4)
        attempts = [dict(start=0, end=saved, recorded=True, lines=rows[:stop])]
        if finish:
            attempts.append(dict(start=saved, end=12, recorded=True, lines=rows[saved * 16:]))
        review = dict(format='apex-payout-review-v1', interval=4, attempts=attempts,
                      interruption=stop if 0 < stop < 256 else None,
                      status='complete' if finish else 'interrupted',
                      trace_sha256=sha256(joined(rows)).hexdigest() if finish else None)
        path = self.root / name
        path.write_bytes(encode(review))
        return path

    def cli(self, *args, ok=True, script=SCRIPT):
        def snapshot():
            return {f: f.stat().st_ctime_ns for f in self.root.rglob('*')}

        before = snapshot()
        process = subprocess.run([sys.executable, script, '--json', *args], cwd=self.root,
                                 text=True, capture_output=True, timeout=10)
        self.assertEqual(snapshot(), before)
        self.assertEqual(process.returncode, 0 if ok else 1, process.stderr + process.stdout)
        self.assertFalse(process.stderr)
        result = json.loads(process.stdout)
        self.assertIs(result['ok'], ok)
        return result

    def test_detached_mixed_coverage_replay_and_strict_mode(self):
        detached = self.root / 'scripts'
        detached.mkdir()
        for path in SCRIPT.parent.glob('*.py'):
            shutil.copyfile(path, detached / path.name)
        files = [self.bundle('full A', 149, finish=True), self.bundle('full B', 128, finish=True),
                 self.bundle('short A', 149), self.bundle('short B', 128)]
        result = self.cli(*files, '--reference', self.reference, script=detached / SCRIPT.name)
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['complete_records'], 2)
        self.assertTrue(result['trace_only'])
        self.assertEqual([r['replayed_updates'] for r in result['records']], [21, 64, 0, 0])
        self.assertEqual([r['resume_at'] for r in result['records']], [None, None, 129, 65])
        self.assertEqual(result['coverage'], dict(
            common_prefix_updates=128, common_prefix_sha256=sha256(joined(self.rows[:128])).hexdigest(),
            covered_updates=256, cross_checked_updates=256, total_updates=256,
            ranges=[dict(first=1, last=128, records=[1, 2, 3, 4]),
                    dict(first=129, last=149, records=[1, 2, 3]), dict(first=150, last=256, records=[1, 2])]))
        self.assertEqual(result['reference'], dict(sha256=sha256(joined(self.rows)).hexdigest(), matching_rows=258))
        self.assertEqual(self.cli(*files, '--require-complete', ok=False)['status'], 'partial')
        complete = self.cli(*files[:2], '--require-complete')
        self.assertEqual(complete['status'], 'complete')
        self.assertIsNone(complete['reference'])
        self.assertEqual(complete['coverage']['common_prefix_updates'], 256)

    def test_reference_and_same_record_retries_do_not_inflate_coverage(self):
        a = self.bundle('full', 149, finish=True)
        b = self.bundle('interrupted', 128)
        for args in ((), ('--reference', self.reference)):
            result = self.cli(a, b, *args)
            self.assertEqual(result['coverage']['cross_checked_updates'], 128)
            self.assertEqual(result['coverage']['covered_updates'], 256)
        shorter = self.bundle('shorter', 33)
        partial = self.cli(shorter, b, '--reference', self.reference)
        self.assertEqual(partial['reference']['matching_rows'], 128)
        self.assertEqual(partial['coverage']['covered_updates'], 128)
        self.assertEqual(partial['coverage']['cross_checked_updates'], 33)
        self.assertEqual(self.cli(b, self.bundle('empty', 0), ok=False)['status'], 'insufficient')

    def test_earliest_disagreement_across_all_inputs_and_groups(self):
        a = self.bundle('a', 100)
        b = self.bundle('b', 99, changes={90: 'update=90 sha256=' + 'a' * 64})
        c = self.bundle('c', 128, changes={29: 'update=29 sha256=' + 'b' * 64})
        d = self.bundle('d', 149, changes={29: 'update=29 sha256=' + 'c' * 64})
        for options in ((), ('--reference', self.reference)):
            result = self.cli(a, b, c, d, *options, ok=False)
            self.assertEqual(result['status'], 'conflict')
            self.assertEqual(result['coverage']['common_prefix_updates'], 28)
            self.assertEqual(result['coverage']['cross_checked_updates'], 28)
            first = result['first_conflict']
            self.assertEqual(first['update'], 29)
            self.assertEqual([g['records'] for g in first['groups']], [[1, 2], [3], [4]])
            self.assertEqual(first['groups'][0]['reference'], bool(options))
            self.assertEqual(first['groups'][0]['line_sha256'], sha256(joined(self.rows[28:29])).hexdigest())

    def test_disagreement_after_shortest_record_or_only_with_reference(self):
        a, b = self.bundle('a', 128), self.bundle('b', 149)
        c = self.bundle('c', 160, changes={141: 'update=141 sha256=' + 'd' * 64})
        report = self.cli(a, b, c, ok=False)
        self.assertEqual(report['coverage']['common_prefix_updates'], 128)
        self.assertEqual(report['coverage']['cross_checked_updates'], 140)
        self.assertEqual([g['records'] for g in report['first_conflict']['groups']], [[2], [3]])
        report = self.cli(a, c, '--reference', self.reference, ok=False)
        self.assertEqual(report['reference']['matching_rows'], 140)
        self.assertEqual(report['first_conflict']['update'], 141)
        self.assertEqual(report['first_conflict']['groups'][-1]['records'], [])
        self.assertTrue(report['first_conflict']['groups'][-1]['reference'])

    def test_full_update_sequence_does_not_imply_publication(self):
        a = self.bundle('published', 149, finish=True)
        b = self.bundle('pending', 258)
        self.assertEqual(self.cli(a, b, '--require-complete', ok=False)['status'], 'partial')
        for row, kind in ((257, 'payout'), (258, 'completion')):
            changed = self.rows[row - 1].replace('89/128', '88/128').replace('bb', 'aa')
            other = self.bundle('other', 258, changes={row: changed})
            result = self.cli(a, other, ok=False)
            self.assertEqual(result['coverage']['common_prefix_updates'], 256)
            self.assertEqual(result['first_conflict']['kind'], kind)
            self.assertEqual(result['first_conflict']['row'], row)
            self.assertIsNone(result['first_conflict']['update'])

    def test_archived_reviews_against_published_trace(self):
        names = ('stall', 'boundary', 'stall-prefix', 'boundary-prefix')
        files = [ARCHIVE / 'review' / (name + '.json') for name in names]
        trace = ARCHIVE / 'updates.txt'
        result = self.cli(*files, '--reference', trace, '--pairs')
        digest = '348532ef56f3e9110e9ad1d92ffde97a6d54ac018fbad1d2b40c32e4dc0cea29'
        self.assertEqual(result['reference'], dict(sha256=digest, matching_rows=258))
        self.assertEqual(result['coverage']['common_prefix_updates'], 128)
        self.assertEqual(result['coverage']['cross_checked_updates'], 256)
        self.assertEqual(result['complete_records'], 2)
        self.assertEqual([r['trace_sha256'] for r in result['records']], [digest, digest, None, None])
        self.assertEqual([r['observed_rows'] for r in result['records']], [258, 258, 149, 128])
        self.assertEqual([r['replayed_updates'] for r in result['records']], [21, 64, 0, 0])
        self.assertEqual([r['resume_at'] for r in result['records']], [None, None, 129, 65])
        self.assertEqual(len(result['pairs']), 10)
        self.assertEqual(sum(p['status'] == 'complete' for p in result['pairs']), 3)
        for pair in result['pairs']:
            self.assertEqual(pair['matching_rows'], pair['overlap_rows'])
        self.assertEqual(result['later_conflicts'], [])
        for full, prefix in zip(files[:2], files[2:]):
            first = json.loads(full.read_bytes())['review']['attempts'][0]
            self.assertEqual(json.loads(prefix.read_bytes())['review']['attempts'], [first])

    def test_independent_pairs_and_distinct_later_diagnostics(self):
        a = self.bundle('a', 128, finish=True)
        b = self.bundle('b', 149, changes={48: 'update=48 sha256=' + 'a' * 64})
        c = self.bundle('c', 141, finish=True, changes={101: 'update=101 sha256=' + 'c' * 64})
        d = self.bundle('d', 96)
        options = (a, b, c, d, '--reference', self.reference)
        plain = self.cli(*options, ok=False)
        self.assertNotIn('pairs', plain)
        result = self.cli(*options, '--pairs', ok=False)
        self.assertEqual(result['coverage'], plain['coverage'])
        self.assertEqual(result['first_conflict']['update'], 48)
        self.assertEqual(result['coverage']['cross_checked_updates'], 47)
        pairs = {(p['left'], p['right']): p for p in result['pairs']}
        self.assertEqual(pairs[1, 'reference']['status'], 'complete')
        self.assertEqual(pairs[1, 'reference']['matching_rows'], 258)
        self.assertEqual(pairs[1, 2]['matching_updates'], 47)
        self.assertEqual(pairs[1, 3], dict(left=1, right=3, status='conflict', overlap_rows=258,
                                          matching_rows=100, matching_updates=100, first_conflict_row=101))
        self.assertEqual(pairs[3, 'reference']['first_conflict_row'], 101)
        self.assertEqual(pairs[3, 4]['status'], 'prefix')
        self.assertEqual(pairs[3, 4]['matching_rows'], 96)
        later, = result['later_conflicts']
        self.assertEqual(later['row'], 101)
        self.assertEqual(later['fields'], [dict(name='sha256', values=[f'{101:064x}', 'c' * 64], deltas=None)])
        self.assertEqual([g['records'] for g in later['groups']], [[1, 2], [3]])

    def test_exact_payout_fields_and_final_digest(self):
        changed = self.rows[-2].replace('89/128', '87/128').replace('0.5 ', '0.50000000000000001 ')
        changed = changed.replace('0.81 ', '0.810 ').replace('max_error=0.0', 'max_error=1e-23')
        a = self.bundle('a', 149, finish=True, changes={257: changed})
        b = self.bundle('b', 128, finish=True, changes={258: self.rows[-1].replace('bb', 'cc')})
        result = self.cli(a, b, '--pairs', '--reference', self.reference, ok=False)
        conflict = result['first_conflict']
        self.assertEqual(conflict['baseline_group'], 2)
        self.assertEqual(conflict['fields'], [
            dict(name='delayed_eps_0.1', values=['87/128', '89/128'], deltas=['-2/128', '0/128']),
            dict(name='Q_now', values=['0.50000000000000001', '0.5'], deltas=['1E-17', '0']),
            dict(name='Q_later', values=['0.810', '0.81'], deltas=['0', '0']),
            dict(name='max_error', values=['1e-23', '0.0'], deltas=['1E-23', '0'])])
        later, = result['later_conflicts']
        self.assertEqual(later['kind'], 'completion')
        self.assertEqual(later['fields'], [dict(name='sha256', values=['b' * 64, 'c' * 64], deltas=None)])
        self.assertEqual([p['matching_rows'] for p in result['pairs']], [256, 256, 257])
        reverse = self.cli(a, b, '--pairs', ok=False)['first_conflict']
        self.assertEqual(reverse['baseline_group'], 1)
        self.assertEqual(reverse['fields'][1]['deltas'], ['0', '-1E-17'])

    def test_pairs_handle_missing_and_unpublished_reports(self):
        a = self.bundle('a', 149, finish=True)
        b = self.bundle('b', 257)
        c = self.bundle('c', 258)
        result = self.cli(a, b, c, '--pairs')
        self.assertEqual([p['matching_rows'] for p in result['pairs']], [257, 258, 257])
        self.assertTrue(all(p['status'] == 'prefix' for p in result['pairs']))
        result = self.cli(a, self.bundle('empty', 0), b, '--pairs', ok=False)
        self.assertEqual(result['status'], 'insufficient')
        self.assertEqual([p['status'] for p in result['pairs']], ['insufficient', 'prefix', 'insufficient'])
        self.assertEqual([p['matching_updates'] for p in result['pairs']], [0, 256, 0])

    def test_plain_report_locates_the_first_conflict(self):
        a = self.bundle('a', 128)
        b = self.bundle('b', 149, changes={96: 'update=96 sha256=' + 'c' * 64})
        process = subprocess.run([sys.executable, SCRIPT, a, b, '--reference', self.reference, '--pairs'],
                                 cwd=self.root, text=True, capture_output=True, timeout=10)
        self.assertEqual(process.returncode, 1)
        self.assertIn('first_conflict=update row=96', process.stdout)
        self.assertIn('records=[1] reference=True', process.stdout)
        self.assertIn('records=[2] reference=False', process.stdout)
        self.assertIn('common_prefix_updates=95', process.stdout)
        self.assertIn('pair=1,reference status=prefix matching_rows=128/128', process.stdout)
        self.assertIn('sha256=' + 'c' * 64, process.stdout)
        self.assertIn('trace row 96', process.stderr)

    def test_invalid_input_and_duplicates_never_count_as_distinct_records(self):
        a = self.bundle('a', 101)
        b = self.bundle('b', 149, finish=True)
        copy = self.root / 'copy'
        shutil.copyfile(a, copy)
        for args in ((a,), (a, a), (a, b, copy), (a, self.root / 'missing'), (a, self.root),
                     (a, b, '--reference', a)):
            result = self.cli(*args, ok=False)
            self.assertEqual(result['status'], 'invalid')
            self.assertNotIn('coverage', result)
        self.assertIn('records 1 and 3', self.cli(a, b, copy, ok=False)['error'])
        original = b.read_bytes()
        b.write_bytes(original[:-1])
        self.assertIn('record 2', self.cli(a, b, ok=False)['error'])
        review = json.loads(original)['review']
        review['attempts'][1]['lines'][0] = 'update=129 sha256=' + 'f' * 64
        b.write_bytes(encode(review))
        self.assertIn('replayed update 129', self.cli(a, b, ok=False)['error'])


if __name__ == '__main__':
    unittest.main()
