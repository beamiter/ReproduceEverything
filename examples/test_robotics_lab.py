"""Audit the shipped experiment records without Julia, weights or simulators."""

import json
import unittest

import robotics_lab as lab


def read(path):
    return json.loads((lab.ROOT / path).read_bytes())


class RoboticsLabTests(unittest.TestCase):
    def test_export_round_trip_and_script_boundary(self):
        data = lab.collect()
        self.assertEqual(len(data['sources']), 10)
        self.assertEqual(len(data['restarts']), 120)
        self.assertEqual(len(data['turns']['reference']), 81)
        self.assertEqual(sum(len(rows) for group in data['crossings'].values()
                             for rows in group.values()), 24)
        data['restarts'][0]['clip'] = '</script><script>throw 1</script>'
        html = lab.render(data)
        raw = html.split('id="data">', 1)[1].split('</script>', 1)[0]
        self.assertEqual(json.loads(raw), data)
        self.assertNotIn('<!--DATA-->', html)

    def test_turns_check_time_alignment_and_geometry(self):
        commands = read('unitree/examples/turns.json')
        report = read('unitree/results/turns.json')
        model = report['robots'][0]
        model['raw'], model['tracked'] = model['tracked'], model['raw']
        with self.assertRaisesRegex(ValueError, 'feedback mode'):
            lab.turns(report, commands)
        model['raw'], model['tracked'] = model['tracked'], model['raw']
        report['reference_path'][10][0] += 0.2
        with self.assertRaisesRegex(ValueError, 'reference'):
            lab.turns(report, commands)
        report['sample_seconds'][10] += 0.02
        with self.assertRaisesRegex(ValueError, 'sample times'):
            lab.turns(report, commands)

    def test_restarts_use_keys_and_both_walk_durations(self):
        path = 'supervisualmimic/results/balance/'
        a, b = [read(path+name+'-timing.json') for name in ('restart', 'settled')]
        pairs = lab.restarts(a, b)
        self.assertEqual({r['seed'] for r in pairs}, set(range(2, 22)))
        b['rows'].reverse()
        self.assertEqual(lab.restarts(a, b), pairs)
        b['rows'][0]['walks'][1] += 1
        with self.assertRaisesRegex(ValueError, 'unmatched'):
            lab.restarts(a, b)
        b['rows'][0] = b['rows'][1]
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            lab.restarts(a, b)

    def test_walk_scores_are_recomputed_from_measurements(self):
        report = read('supervisualmimic/results/balance/settled-timing.json')
        row = next(r for r in report['rows'] if r['passed'])
        row['segments'][1]['forward'] = 0
        with self.assertRaisesRegex(ValueError, 'segment outcome'):
            lab.check_walk(row, report['rules'], report['schedule'])

    def test_crossing_direction_state_and_totals(self):
        reports = {p: read(f'rpl/results/stones/crossing/{p}-backward.json') for p in lab.POLICIES}
        with self.assertRaisesRegex(ValueError, 'command'):
            lab.crossings(reports, 1)
        reports['original']['total']['crossed'] += 1
        with self.assertRaisesRegex(ValueError, 'totals'):
            lab.crossings(reports, -1)
        reports['original']['rows'][0]['state_sha256'] = 'another state'
        with self.assertRaisesRegex(ValueError, 'starting conditions'):
            lab.crossings(reports, -1)

    def test_direction_comparison_cannot_switch_maps(self):
        starts = {}
        for direction in ('forward', 'backward'):
            reports = {p: read(f'rpl/results/stones/crossing/{p}-{direction}.json') for p in lab.POLICIES}
            if direction == 'forward':
                lab.crossings(reports, 1, starts)
            else:
                for report in reports.values():
                    report['rows'][0]['terrain_sha256'] = 'other map'
                with self.assertRaisesRegex(ValueError, 'starting conditions'):
                    lab.crossings(reports, -1, starts)


if __name__ == '__main__':
    unittest.main()
