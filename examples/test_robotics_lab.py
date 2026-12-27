"""Audit the shipped experiment records without Julia, weights or simulators."""

from collections import Counter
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

    def test_regrading_preserves_fixed_checks_and_excludes_partial_measurements(self):
        rows = lab.collect()['restarts']
        stages = [Counter(r['checks'][i]['stage'] for r in rows) for i in (0, 1)]
        self.assertEqual(stages, [
            {None: 80, 'walk1': 1, 'stop1': 3, 'walk2': 34, 'stop2': 2},
            {None: 75, 'walk1': 1, 'stop1': 3, 'walk2': 36, 'stop2': 5}])
        for row in rows:
            for check, fall in zip(row['checks'], row['falls']):
                self.assertEqual(check['stage'] is None, fall is None)
                if fall is not None:
                    self.assertIsNone(check['lateral'])
                    self.assertIsNone(check['drift'])

        def grade(row, lateral, drift):
            return [c['stage'] is None and not c['fixed'] and c['lateral'] <= lateral
                    and c['drift'] <= drift for c in row['checks']]

        self.assertTrue(all(grade(r, .5, .25) == r['passed'] for r in rows))
        for lateral, drift, counts in [(.5, .25, (35, 16, 10, 59)), (.25, .25, (64, 13, 10, 33)),
                                       (.5, .1, (97, 9, 5, 9)), (1, .5, (30, 16, 10, 64))]:
            scores = Counter(tuple(grade(r, lateral, drift)) for r in rows)
            self.assertEqual(tuple(scores[a, b] for b in (False, True) for a in (False, True)), counts)
        self.assertEqual([c['fixed'] for r in rows for c in r['checks'] if c['fixed']], [['speed']])

    def test_fall_stages_include_command_end_frame(self):
        schedule = {'stand': 50, 'stop': 100}
        for start, end, label in [(1, 50, 'stand'), (51, 175, 'walk1'), (176, 275, 'stop1'),
                                  (276, 575, 'walk2'), (576, 675, 'stop2')]:
            for frame in (start, end):
                self.assertEqual(lab.fall_stage(frame, [125, 300], schedule), label)
        with self.assertRaisesRegex(ValueError, 'fall after'):
            lab.fall_stage(676, [125, 300], schedule)

    def test_regrading_uses_all_stops_and_rejects_corrupt_sources(self):
        report = read('supervisualmimic/results/balance/settled-timing.json')
        row = next(r for r in report['rows'] if r['passed'])

        def check():
            return lab.check_walk(row, report['rules'], report['schedule'])

        row['max_lateral'] = .5
        for target, field in [(row, 'warmup_drift')] + [(s, 'stop_drift') for s in row['segments']]:
            old, target[field] = target[field], .25
            self.assertEqual(check()['drift'], .25)
            target[field] = old
        row['segments'][0]['end_speed'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'segment measurement'):
            check()
        row = next(r for r in report['rows'] if r['fall'])
        row['max_lateral'] = float('inf')
        with self.assertRaisesRegex(ValueError, 'drift measurement'):
            check()
        row['fall_s'] += .02
        with self.assertRaisesRegex(ValueError, 'walk length'):
            check()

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
