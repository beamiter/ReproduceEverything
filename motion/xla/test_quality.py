"""Supplementary coverage and export linkage regression tests."""
from copy import deepcopy
from pathlib import Path
import unittest

from quality import read, stats, verify_archived_quality, verify_quality

ROOT = Path(__file__).resolve().parents[1] / 'benchmark_results/mimic/xla'


class QualityCoverageTests(unittest.TestCase):
    def setUp(self):
        self.data = read(ROOT / 'quality-blinkmimic-fine.json')
        self.trials = [read(ROOT / name) for name in read(ROOT / 'index.json')]

    def verify_removed(self, predicate):
        data = deepcopy(self.data)
        data['rows'] = [r for r in data['rows'] if not predicate(r)]
        data['by_point'] = stats(data['rows'])
        with self.assertRaisesRegex(ValueError, 'Missing or unexpected supplementary'):
            verify_quality(data, self.trials)

    def test_whole_seed_missing(self):
        self.verify_removed(lambda r: r['seed'] == 1)

    def test_whole_point_missing(self):
        self.verify_removed(lambda r: r['point'] == '2000')

    def test_request_required(self):
        del self.data['requested_trials']
        with self.assertRaisesRegex(ValueError, 'Missing supplementary request'):
            verify_quality(self.data, self.trials)

    def test_archived_conversion_linkage(self):
        self.assertEqual(len(verify_archived_quality(ROOT, self.trials)), 3)
        data = deepcopy(self.data)
        data['rows'][0]['torch_sha256'] = '0' * 64
        exports = read(ROOT / 'check-exports.json')['exports']
        with self.assertRaisesRegex(ValueError, 'different weights'):
            verify_quality(data, self.trials, exports)


if __name__ == '__main__':
    unittest.main()
