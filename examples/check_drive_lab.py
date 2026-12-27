"""Optional Firefox check of a generated drive lab and its CSV downloads."""

import argparse
import csv
import math
from pathlib import Path
import unittest

from playwright.sync_api import sync_playwright


def reference(rows, steering, offset=None, trims=None):
    """Rebuild poses from longitudinal commands without using displayed positions."""
    poses = [(0., 0., 0.)]
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        if steering:
            x, y, heading = poses[-1]
            bias = math.radians(float(a['bias_deg'])) if offset is None else offset
            delta = float(a['steer_rad']) + bias
            if trims is not None:
                delta += trims[i // 40]
            curvature = math.tan(delta) / 2.7
            distance = float(b['distance_m']) - float(a['distance_m'])
            turn = curvature * distance
            # A chord avoids subtracting almost equal sines on straight sections.
            chord = 2 * math.sin(turn/2) / curvature if curvature else distance
            dx = chord * math.cos(heading + turn/2)
            dy = chord * math.sin(heading + turn/2)
        else:
            stride = round(40 * float(a['step_s']))
            start = i - i % stride
            x, y, heading = poses[start]
            distance = float(rows[start]['speed_m_s']) * ((i + 1 - start) / 40)
            turn = distance * math.tan(float(rows[start]['steer_rad'])) / 2.7
            dx, dy = distance * math.cos(heading), distance * math.sin(heading)
        poses.append((x + dx, y + dy, heading + turn))
    return poses


def check_predictions(test, rows):
    """Check every exported first-order pose by centred differences in radians."""
    h = 1e-6
    baseline = reference(rows, True, 0.)
    left, right = reference(rows, True, h), reference(rows, True, -h)
    for row, pose, plus, minus in zip(rows, baseline, left, right):
        offset = math.radians(float(row['bias_deg']))
        for key, x, p, m in zip(('x_m', 'y_m', 'heading_rad'), pose, plus, minus):
            test.assertAlmostEqual(float(row[key]), x, delta=1e-10)
            predicted = x + offset * (p - m) / (2*h)
            test.assertAlmostEqual(float(row['predicted_' + key]), predicted, delta=5e-8)


def edit_scores(rows, trims):
    """Evaluate each feasible one-second change by integrating from time zero."""
    baseline = reference(rows, True, 0.)
    distance = float(rows[0].get('lookahead_m', 0))

    def metrics(schedule):
        path = reference(rows, True, trims=schedule)
        rms = math.sqrt(sum(math.dist(x[:2], y[:2])**2 for x, y in zip(path, baseline))/320)
        yaw = abs(math.remainder(path[-1][2] - baseline[-1][2], math.tau))
        return rms, math.degrees(yaw), (rms**2 + (2*distance*math.sin(yaw/2))**2)/2

    start = int(rows[0]['delay_s'])
    original = metrics(trims)
    options = []
    for i in range(start, 8):
        chosen, score, count = trims[i], original, 1
        for step in range(-24, 25):
            angle = step * (math.pi / 720)
            if abs(angle-trims[i]) <= 1e-12:
                continue
            trial = trims.copy()
            trial[i] = angle
            if ('max_trim_change_deg' in rows[0] and
                    any(abs(a-b) > math.radians(3) for a, b in zip([0.]+trial, trial))):
                continue
            count += 1
            candidate = metrics(trial)
            if candidate[-1] < score[-1]-1e-10:
                chosen, score = angle, candidate
        options.append((i, chosen, score, count))
    return original, options


class DriveLabCheck(unittest.TestCase):
    def check_correction(self, page, reader, choice, phase, delayed=False, lookahead=0, limited=False):
        setting = 'delay_s' if delayed else 'trim_start_s'
        other = 'calibrated_' if delayed else 'biased_'
        columns = ['scene', 'bias_deg', 't_s', 'distance_m', 'speed_m_s', 'acceleration_m_s2',
                   'steer_rad', setting, 'trim_rad']
        fields = ('x_m', 'y_m', 'heading_rad')
        for prefix in ('', other, 'corrected_'):
            columns.extend(prefix + k for k in fields)
        columns += [other+'error_m', 'error_m']
        if lookahead:
            columns.append('lookahead_m')
        if limited:
            columns.append('max_trim_change_deg')
        self.assertEqual(reader.fieldnames, columns)
        rows = list(reader)
        self.assertEqual(len(rows), 321)
        trims = [float(rows[40*i]['trim_rad']) for i in range(8)]
        self.assertTrue(all(abs(angle) <= math.radians(6.) for angle in trims))
        if delayed:
            self.assertEqual(trims[:phase], [0.] * phase)
            peak_change = math.degrees(max(abs(x-y) for x, y in zip(trims, [0.] + trims[:-1])))
            if limited:
                self.assertLessEqual(peak_change, 3 + 1e-12)
                self.assertTrue(all(float(row['max_trim_change_deg']) == 3 for row in rows))
                for graph in ('unlimitedSteps', 'limitedSteps'):
                    self.assertEqual(page.locator('#'+graph).get_attribute('d').count('H'), 8)
            self.assertEqual(page.locator('#trimGraph').is_visible(), limited)
            self.assertEqual(page.locator('#maxChange').inner_text().split()[-1], f'{peak_change:.2f}°')
            applied = trims
            calibration = [0.] * phase + [-math.radians(choice)] * (8-phase)
        else:
            self.assertEqual(trims, [trims[0]] * 8)
            applied = [trims[0] if i == phase else 0. for i in range(8)]
            calibration = None
        # Re-integrate the entire trip, including the rigidly transformed tail.
        baseline = reference(rows, True, 0.)
        comparison = reference(rows, True, trims=calibration)
        corrected = reference(rows, True, trims=applied)
        errors, before = [], []
        title = page.locator('#title').text_content()
        for i, row in enumerate(rows):
            self.assertNotIn(None, row)
            self.assertEqual(row['scene'], title)
            self.assertEqual(float(row['t_s']), i/40)
            self.assertEqual(float(row['bias_deg']), choice)
            self.assertEqual(int(row[setting]), phase)
            if lookahead:
                self.assertEqual(float(row['lookahead_m']), lookahead)
            self.assertEqual(float(row['trim_rad']), trims[min(i // 40, 7)])
            for prefix, path in (('', baseline), (other, comparison), ('corrected_', corrected)):
                self.assertLess(math.dist(path[i], [float(row[prefix + k]) for k in fields]), 1e-10)
            before.append(math.dist(baseline[i][:2], comparison[i][:2]))
            self.assertAlmostEqual(float(row[other+'error_m']), before[-1], delta=1e-10)
            errors.append(math.dist(baseline[i][:2], corrected[i][:2]))
            self.assertAlmostEqual(float(row['error_m']), errors[i], delta=1e-10)
        if delayed:
            goal = page.locator('#goals button[aria-pressed=true]')
            self.assertLess(sum(x*x for x in errors), sum(x*x for x in before))
            for key, distances in (('#before', before), ('#after', errors)):
                rms = math.sqrt(sum(x*x for x in distances[1:])/320)
                self.assertAlmostEqual(float(page.locator(key).text_content().split()[0]),
                                       rms, delta=.000501)
            self.assertEqual(goal.locator('.position').inner_text(), f'{rms:.3f} m')
            for key, path in (('#yawBefore', comparison), ('#yawAfter', corrected)):
                turn = math.remainder(path[-1][2] - baseline[-1][2], math.tau)
                degrees = abs(math.degrees(turn))
                label = '<0.01°' if 0 < degrees < .005 else f'{degrees:.2f}°'
                self.assertEqual(page.locator(key).inner_text(), label)
            self.assertEqual(goal.locator('.heading').inner_text(), label)
            if lookahead:
                # Exporting from the angular chart must still preserve metre-valued CSV errors.
                yaw = [abs(math.degrees(math.remainder(a[2]-b[2], math.tau)))
                       for a, b in zip(corrected, baseline)]
                self.assertEqual(page.locator('#errorUnit').inner_text(), '°')
                self.assertAlmostEqual(float(page.locator('#peak').inner_text()), max(yaw), delta=.00501)
                value = page.locator('#error').inner_text()
                if value == '<0.01':
                    self.assertLess(yaw[160], .005)
                else:
                    self.assertAlmostEqual(float(value), yaw[160], delta=.00501)
                self.assertTrue(page.locator('#otherCurve').get_attribute('d'))
                page.locator('#chartMetric button').first.click()
                self.assertEqual(page.locator('#errorUnit').inner_text(), 'm')
            for i, label in enumerate(page.locator('#schedule b').all_text_contents()):
                if i < phase:
                    self.assertEqual(label, '未发现')
                else:
                    self.assertAlmostEqual(float(label.rstrip('°')), math.degrees(trims[i]), delta=.00501)
        else:
            label = page.locator('#phases button[aria-pressed=true] b')
            self.assertAlmostEqual(float(label.text_content()), errors[-1], delta=.000501)
        self.assertAlmostEqual(float(page.locator('#peak').text_content()), max(errors), delta=.00501)
        self.assertAlmostEqual(float(page.locator('#error').text_content()), errors[160], delta=.00501)
        return (peak_change, rms, degrees) if delayed else errors[-1]

    def check_csv(self, page, reader, steering, choice):
        columns = ['scene', 'bias_deg' if steering else 'step_s', 't_s', 'distance_m',
                   'speed_m_s', 'acceleration_m_s2', 'steer_rad']
        for prefix in (('', 'biased_', 'predicted_') if steering else ('', 'euler_')):
            columns.extend(prefix + k for k in ('x_m', 'y_m', 'heading_rad'))
        columns += ['error_m', 'residual_m'] if steering else ['error_m']
        self.assertEqual(reader.fieldnames, columns)
        rows = list(reader)
        self.assertEqual(len(rows), 321)
        self.assertTrue(all(None not in row and None not in row.values() for row in rows))
        if steering:
            check_predictions(self, rows)
        prefix = 'biased_' if steering else 'euler_'
        errors = []
        for i, (row, pose) in enumerate(zip(rows, reference(rows, steering))):
            self.assertEqual(float(row['t_s']), i/40)
            self.assertEqual(float(row['bias_deg' if steering else 'step_s']), choice)
            point = [float(row[prefix + k]) for k in ('x_m', 'y_m', 'heading_rad')]
            self.assertLess(math.dist(pose, point), 1e-10)
            errors.append(math.dist(pose[:2], [float(row['x_m']), float(row['y_m'])]))
            self.assertAlmostEqual(float(row['error_m']), errors[-1], delta=1e-10)
            if steering:
                prediction = [float(row[k]) for k in ('predicted_x_m', 'predicted_y_m')]
                self.assertAlmostEqual(float(row['residual_m']),
                                       math.dist(pose[:2], prediction), delta=1e-10)
        self.assertEqual(rows[0]['scene'], page.locator('#title').text_content())
        self.assertAlmostEqual(float(page.locator('#peak').text_content()), max(errors), delta=.00501)
        self.assertAlmostEqual(float(page.locator('#error').text_content()), errors[160], delta=.00501)

    def check_recovery(self, page, download_csv, scene, choice, delay, observed):
        title = page.locator('#title').text_content()
        for limited in (False, True):
            page.locator('#changeOptions button').nth(int(limited)).click()
            for index, distance in enumerate((0, 2.7, 8)):
                page.locator('#goals button').nth(index).click()
                if distance:
                    page.locator('#chartMetric button').last.click()
                download = download_csv()
                suffix = f'-lookahead{distance}m' if distance else ''
                if limited:
                    suffix += '-change3deg'
                name = f'drive-{scene}-bias{choice:g}deg-delay{delay}s{suffix}.csv'
                self.assertEqual(download.suggested_filename, name)
                with download.path().open(encoding='utf-8-sig', newline='') as file:
                    result = self.check_correction(page, csv.DictReader(file), choice,
                                                   delay, True, distance, limited)
                observed[title, choice, delay, distance, 3 if limited else 0] = result
                _, rms, yaw = result
                if index:
                    self.assertLess(yaw, previous_yaw)
                    def cost(position, angle):
                        return position**2 + (2*distance*math.sin(math.radians(angle)/2))**2
                    self.assertLessEqual(cost(rms, yaw), cost(previous_rms, previous_yaw)+1e-10)
                previous_rms, previous_yaw = rms, yaw

    def check_catalog(self, page, download_csv, observed):
        self.assertEqual(len(observed), 432)
        page.locator('#catalog summary').click()
        rows = page.locator('#caseRows tr')
        page.wait_for_function("document.querySelectorAll('#caseRows tr').length === 72")
        for metric, name in enumerate(('change', 'rms', 'yaw')):
            page.locator('#rank').select_option(name)
            scores = []
            # The last goal visited in the sweep is d = 8 m.
            for title, bias, delay in rows.evaluate_all(
                    'rs => rs.map(r => Array.from(r.cells).slice(0,3).map(c => c.textContent))'):
                key = title, float(bias.rstrip('°')), int(delay.split()[0]), 8
                diff = observed[key + (3,)][metric] - observed[key + (0,)][metric]
                scores.append(-diff if metric == 0 else diff)
            self.assertEqual(len(scores), 72)
            for a, b in zip(scores, scores[1:]):
                self.assertGreaterEqual(a + 1e-10, b)
        download = download_csv('#exportAll')
        self.assertEqual(download.suggested_filename, 'drive-recovery-summary.csv')
        with download.path().open(encoding='utf-8-sig', newline='') as file:
            reader = csv.DictReader(file)
            metrics = ['peak_trim_change_deg', 'rms_m', 'final_heading_error_deg']
            self.assertEqual(reader.fieldnames, ['scene', 'bias_deg', 'delay_s', 'lookahead_m',
                                                  'max_trim_change_deg'] + metrics)
            for row in reader:
                self.assertIn(row['max_trim_change_deg'], ('', '3'))
                key = (row['scene'], float(row['bias_deg']), int(row['delay_s']),
                       float(row['lookahead_m']), int(row['max_trim_change_deg'] or 0))
                expected = observed.pop(key)
                for field, value in zip(metrics, expected):
                    self.assertAlmostEqual(float(row[field]), value, delta=1e-10)
        self.assertFalse(observed)
        first = rows.first.locator('td').first.inner_text()
        page.locator('#changeOptions button').first.click()
        rows.first.locator('button').click()
        self.assertEqual(page.locator('#title').inner_text(), first)
        self.assertEqual(page.locator('#changeOptions button').last.get_attribute('aria-pressed'), 'true')
        self.assertEqual(page.locator('#time').input_value(), '320')
        page.locator('#steps').click()
        self.assertEqual(page.locator('#time').input_value(), '160')
        page.locator('#catalog summary').click()

    def check_suggestions(self, page, download_csv, source):
        """Enumerate all feasible single edits from scratch, then apply and undo the best."""
        q = page.locator
        q('#advice summary').click()
        with source.path().open(encoding='utf-8-sig', newline='') as file:
            rows = list(csv.DictReader(file))
        trims = [float(row['trim_rad']) for row in rows[:-1:40]]
        original, scores = edit_scores(rows, trims)
        start = int(rows[0]['delay_s'])
        best, lowest = None, original[-1]
        for width in (320, 390, 820, 1366):
            page.set_viewport_size({'width': width, 'height': 900})
            self.assertEqual(page.evaluate('document.documentElement.scrollWidth'), width)
        report = download_csv('#saveSuggestions')
        self.assertEqual(report.suggested_filename, 'drive-suggestions.csv')
        with report.path().open(encoding='utf-8-sig', newline='') as file:
            options = list(csv.DictReader(file))
        self.assertEqual(len(options), 8-start)
        self.assertEqual(q('#options tr').count(), len(options))
        for row, (i, chosen, score, count) in zip(options, scores):
            self.assertEqual((int(row['start_s']), int(row['candidates'])), (i, count))
            self.assertEqual((float(row['trim_rad']), float(row['suggested_trim_rad'])), (trims[i], chosen))
            for prefix, values in (('', original), ('suggested_', score)):
                for key, expected in zip(('rms_m', 'final_heading_error_deg', 'cost_m2'), values):
                    self.assertAlmostEqual(float(row[prefix+key]), expected, delta=1e-10)
            self.assertAlmostEqual(float(row['gain_m2']), original[-1]-score[-1], delta=1e-10)
            if score[-1] < lowest-1e-10:
                best, lowest = i, score[-1]
        self.assertEqual([int(r['start_s']) for r in options if int(r['is_best'])], [best])
        self.assertEqual(best, 4)
        q('#applySuggestion').click()
        self.assertTrue(q('#applySuggestion').is_disabled())
        self.assertIn('无法进一步降低', q('#suggestion').inner_text())
        self.assertEqual(q('#after').inner_text(), '1.077 m')
        self.assertEqual(q('#yawAfter').inner_text(), '5.81°')
        with page.expect_download() as event:
            q('#savePlan').click()
        with event.value.path().open(encoding='utf-8-sig', newline='') as file:
            actual = [float(r['trim_rad']) for r in list(csv.DictReader(file))[:-1:40]]
        trims[best] = float(options[best-start]['suggested_trim_rad'])
        self.assertEqual(actual, trims)
        q('#undo').click()
        with page.expect_download() as event:
            q('#savePlan').click()
        self.assertEqual(event.value.path().read_bytes(), source.path().read_bytes())
        self.assertTrue(q('#applySuggestion').is_enabled())
        q('#advice summary').click()

    def check_manual(self, page, download_csv):
        q = page.locator
        q('#headingDemo').click()
        q('#changeOptions button').last.click()
        q('#editToggle').click()
        for width in (320, 390, 820, 1366):
            page.set_viewport_size({'width': width, 'height': 900})
            self.assertEqual(page.evaluate('document.documentElement.scrollWidth'), width)
        self.assertEqual(q('#editInterval').inner_text(), '4–5 s')
        self.assertTrue(q('#undo').is_disabled())
        self.assertEqual(q('#before').inner_text(), q('#after').inner_text())
        # Editing the first command can also move the next one. Undo both together.
        q('#adjust').press('Home')
        self.assertEqual(q('#schedule b').all_text_contents()[4:6], ['-3.00°', '0.00°'])
        q('#undo').click()
        self.assertEqual(q('#editValue').inner_text(), '+3.00°')
        q('#redo').click()
        self.assertEqual(q('#editValue').inner_text(), '-3.00°')
        q('#restore').click()
        q('#less').click()
        q('#less').click()
        self.assertTrue(q('#redo').is_disabled())
        self.assertEqual(q('#editValue').inner_text(), '+2.00°')
        self.assertEqual(q('#yawAfter').inner_text(), '2.61°')
        self.assertEqual(q('#after').inner_text(), '1.233 m')
        self.assertIn('0.7672', q('#cost').inner_text())
        constrained = download_csv('#savePlan')
        self.assertEqual(constrained.suggested_filename,
                         'drive-2-bias-1deg-delay4s-lookahead2.7m-change3deg-manual.csv')
        self.check_suggestions(page, download_csv, constrained)
        q('#changeOptions button').first.click()
        q('#goals button').first.click()
        q('#calibrate').click()
        self.assertEqual(q('#schedule b').all_text_contents()[4:], ['+1.00°']*4)
        q('#schedule button').last.click()
        q('#adjust').press('End')
        self.assertEqual(q('#editValue').inner_text(), '+6.00°')
        unrestricted = download_csv()
        self.assertEqual(unrestricted.suggested_filename, 'drive-2-bias-1deg-delay4s-manual.csv')
        q('#goals button').nth(1).click()
        q('#changeOptions button').last.click()
        self.assertEqual(q('#schedule b').nth(4).inner_text(), '+2.00°')
        for download, limited in ((unrestricted, False), (constrained, True)):
            with download.path().open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 321)
            trims = [float(row['trim_rad']) for row in rows[:-1:40]]
            self.assertEqual(trims[:4], [0.]*4)
            self.assertLessEqual(max(map(abs, trims)), math.radians(6))
            if limited:
                self.assertLessEqual(max(abs(x-y) for x, y in zip(trims, trims[1:])), math.radians(3))
            else:
                for angle, degrees in zip(trims[4:], (1, 1, 1, 6)):
                    self.assertAlmostEqual(angle, math.radians(degrees), delta=1e-15)
            poses = reference(rows, True, trims=trims)
            errors = []
            for row, p, ref in zip(rows, poses, reference(rows, True, 0.)):
                expected = math.dist(p[:2], ref[:2])
                self.assertAlmostEqual(float(row['error_m']), expected, delta=1e-10)
                self.assertLess(math.dist(p, [float(row['corrected_'+k]) for k in
                                             ('x_m', 'y_m', 'heading_rad')]), 1e-10)
                errors.append(expected)
            q('#restore').click()
            q('#scenes button').first.click()
            q('#loadFile').set_input_files(download.path())
            page.wait_for_function("document.getElementById('importStatus').textContent.includes('321')")
            self.assertEqual(q('#time').input_value(), '320')
            self.assertEqual(q('#title').inner_text(), '绕行变道')
            rms = math.sqrt(sum(x*x for x in errors[1:])/320)
            self.assertEqual(q('#after').inner_text(), f'{rms:.3f} m')
            # Round-trip all trajectory columns, including the calibration baseline.
            with page.expect_download() as event:
                q('#savePlan').click()
            self.assertEqual(event.value.path().read_bytes(), download.path().read_bytes())

        # A bad upload must leave the selected plan and history intact.
        lines = constrained.path().read_text(encoding='utf-8-sig').splitlines()
        for sample, column, value in [(1, 19, '-1e-12'), (2, 1, 'NaN'), (7, 8, '0.1'),
                                      (161, 8, '0.06'), (321, 15, '0'), (321, 21, '6')]:
            fields = lines[sample].split(',')
            fields[column] = value
            bad = lines.copy()
            bad[sample] = ','.join(fields)
            q('#loadFile').set_input_files(dict(name='bad.csv', mimeType='text/csv',
                                                buffer='\n'.join(bad).encode()))
            page.wait_for_function("document.getElementById('importStatus').textContent.startsWith('未载入')")
            self.assertEqual(q('#after').inner_text(), '1.233 m')
            q('#chartMetric button').first.click()
            q('#schedule button').nth(4).click()
        q('#undo').click()
        self.assertEqual(q('#after').inner_text(), q('#before').inner_text())
        q('#editToggle').click()
        self.assertTrue(q('#editor').is_hidden())

    def check_iterations(self, page, download_csv):
        """Check the whole search, prefix adoption, invalidation and atomic undo."""
        q = page.locator
        q('#headingDemo').click()
        q('#editToggle').click()
        q('#calibrate').click()

        def snapshot():
            with page.expect_download() as event:
                q('#savePlan').click()
            return event.value.path().read_bytes()

        before = snapshot()
        rows = list(csv.DictReader(before.decode('utf-8-sig').splitlines()))
        trims = [float(row['trim_rad']) for row in rows[:-1:40]]
        q('#iterations summary').click()
        q('#trySteps').click()
        for width in (320, 390, 820, 1366):
            page.set_viewport_size({'width': width, 'height': 900})
            self.assertEqual(page.evaluate('document.documentElement.scrollWidth'), width)
        steps = q('#iterationRows button')
        self.assertEqual(steps.count(), 9)
        report = download_csv('#saveSteps')
        self.assertEqual(report.suggested_filename, 'drive-improvements.csv')
        with report.path().open(encoding='utf-8-sig', newline='') as file:
            history = list(csv.DictReader(file))
        self.assertEqual(len(history), 9)
        schedules = []
        for step, record in enumerate(history):
            self.assertEqual((int(record['step']), int(record['max_steps'])), (step, 8))
            actual = [float(record[f'trim_{i}_rad']) for i in range(8)]
            self.assertEqual(actual, trims)
            schedules.append(actual)
            score, choices = edit_scores(rows, trims)
            for key, value in zip(('rms_m', 'final_heading_error_deg', 'cost_m2'), score):
                self.assertAlmostEqual(float(record[key]), value, delta=1e-10)
            if step:
                self.assertEqual(int(record['start_s']), changed)
                self.assertEqual(float(record['from_trim_rad']), schedules[-2][changed])
                self.assertEqual(float(record['to_trim_rad']), trims[changed])
                self.assertGreater(previous-score[-1], 1e-10)
                self.assertAlmostEqual(float(record['gain_m2']), previous-score[-1], delta=1e-10)
            else:
                self.assertFalse(any(record[k] for k in ('start_s', 'from_trim_rad', 'to_trim_rad')))
                self.assertEqual(float(record['gain_m2']), 0)
            previous = lowest = score[-1]
            changed = None
            for i, angle, candidate, _ in choices:
                if candidate[-1] < lowest-1e-10:
                    changed, chosen, lowest = i, angle, candidate[-1]
            self.assertIsNotNone(changed)
            self.assertEqual(record['status'], 'continue' if step < 8 else 'limit')
            trims[changed] = chosen

        steps.first.click()
        self.assertTrue(q('#applySteps').is_disabled())
        steps.nth(3).click()
        self.assertEqual(snapshot(), before)
        q('#applySteps').click()
        self.assertTrue(q('#preview').is_hidden())
        adopted = snapshot()
        result = list(csv.DictReader(adopted.decode('utf-8-sig').splitlines()))
        self.assertEqual([float(row['trim_rad']) for row in result[:-1:40]], schedules[3])
        q('#undo').click()
        self.assertEqual(snapshot(), before)
        q('#redo').click()
        self.assertEqual(snapshot(), adopted)
        q('#trySteps').click()
        q('#stepLimit').select_option('32')
        self.assertTrue(q('#preview').is_hidden())
        q('#trySteps').click()
        self.assertEqual(steps.count(), 13)
        self.assertIn('不再降低', q('#stopReason').inner_text())
        q('#applySteps').click()
        q('#trySteps').click()
        self.assertEqual(steps.count(), 1)
        self.assertTrue(q('#applySteps').is_disabled())
        q('#changeOptions button').last.click()
        self.assertTrue(q('#preview').is_hidden())
        q('#iterations summary').click()
        q('#editToggle').click()

    def check_page(self, filename, output, editor_only=False):
        errors, requests = [], []
        filenames = set()
        observed = {}
        with sync_playwright() as playwright:
            browser = playwright.firefox.launch()
            page = browser.new_page(offline=True)
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.on('request', lambda req: requests.append(req.url))
            page.goto(filename.resolve().as_uri())
            def download_csv(selector='#download'):
                with page.expect_download() as event:
                    page.locator(selector).click()
                download = event.value
                name = download.suggested_filename
                self.assertNotIn(name, filenames)
                filenames.add(name)
                if output:
                    download.save_as(output / Path(name).name)
                return download

            if editor_only:
                page.locator('#mode button').last.click()
                self.check_manual(page, download_csv)
                self.check_iterations(page, download_csv)
                self.assertEqual(len(filenames), 4)
                self.assertFalse(errors)
                self.assertFalse([url for url in requests if url.startswith(('http:', 'https:'))])
                browser.close()
                return

            for mode, group in enumerate(('periods', 'biases', 'biases', 'biases')):
                page.locator('#mode button').nth(mode).click()
                self.assertEqual(page.locator('#yawStats').is_visible(), mode == 3)
                choices = page.locator('#' + group + ' button')
                self.assertEqual(choices.count(), 5 if mode == 0 else 6)
                for width in (320, 390, 820, 1366):
                    page.set_viewport_size({'width': width, 'height': 900})
                    self.assertEqual(page.evaluate('document.documentElement.scrollWidth'), width)
                for i in range(3):
                    page.locator('#scenes button').nth(i).click()
                    for button in choices.all():
                        button.click()
                        choice = float(button.text_content())
                        phases = page.locator('#phases button')
                        costs = []
                        if mode == 2:
                            self.assertEqual(phases.count(), 8)
                            selected = phases.evaluate_all(
                                "buttons => buttons.findIndex(b => b.getAttribute('aria-pressed') === 'true')")
                        if mode == 3:
                            self.assertEqual(page.locator('#delays button').count(), 4)
                            self.assertEqual(page.locator('#schedule button').count(), 8)
                            self.assertEqual(page.locator('#goals button').count(), 3)
                        for phase in range((1, 1, 8, 4)[mode]):
                            if mode == 2:
                                phases.nth(phase).click()
                            if mode == 3:
                                page.locator('#delays button').nth(phase).click()
                                self.check_recovery(page, download_csv, i+1, choice, phase+1, observed)
                                continue
                            download = download_csv()
                            with download.path().open(encoding='utf-8-sig', newline='') as file:
                                reader = csv.DictReader(file)
                                if mode == 2:
                                    costs.append(self.check_correction(page, reader, choice, phase))
                                else:
                                    self.check_csv(page, reader, mode == 1, choice)
                        if mode == 2:
                            self.assertEqual(selected, costs.index(min(costs)))
                            page.locator('#best').click()
                            self.assertEqual(phases.nth(selected).get_attribute('aria-pressed'), 'true')
            self.assertEqual(len(filenames), 609)
            self.check_catalog(page, download_csv, observed)
            self.check_manual(page, download_csv)
            self.check_iterations(page, download_csv)
            self.assertEqual(len(filenames), 614)
            page.locator('#headingDemo').click()
            self.assertEqual(page.locator('#title').inner_text(), '绕行变道')
            self.assertEqual(page.locator('#time').input_value(), '320')
            self.assertEqual(page.locator('#yawAfter').inner_text(), '1.74°')
            self.assertEqual(page.locator('#errorUnit').inner_text(), '°')
            page.locator('#schedule button').nth(6).click()
            self.assertEqual(page.locator('#time').input_value(), '240')
            self.assertEqual(page.locator('#schedule button').nth(6).get_attribute('aria-current'), 'true')
            page.locator('#mode button').first.click()
            self.assertTrue(page.locator('#recoveryPanel').is_hidden())
            self.assertTrue(page.locator('#yawStats').is_hidden())
            self.assertTrue(page.locator('#catalog').is_hidden())
            self.assertTrue(page.locator('#changePanel').is_hidden())
            self.assertTrue(page.locator('#chartMetric').is_hidden())
            self.assertEqual(page.locator('#errorUnit').inner_text(), 'm')
            self.assertTrue(page.locator('#corrections').is_hidden())
            self.assertFalse(page.locator('#activeArc').get_attribute('d'))
            page.locator('#reset').click()
            self.assertEqual(page.locator('#time').input_value(), '0')
            page.locator('#play').click()
            page.wait_for_function("Number(document.getElementById('time').value) > 0")
            page.locator('#play').click()
            page.locator('#chart').click()
            self.assertTrue(100 < int(page.locator('#time').input_value()) < 200)
            self.assertFalse(errors)
            self.assertFalse([url for url in requests if url.startswith(('http:', 'https:'))])
            browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    parser.add_argument('--output', type=Path, help='optional new directory for checked CSV files')
    parser.add_argument('--editor-only', action='store_true', help='only check manual editing and search')
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True)
    DriveLabCheck().check_page(args.html, args.output, args.editor_only)
    presets = '' if args.editor_only else '609 preset trajectories, 432 summary rows, '
    print('Drive lab passed with ' + presets + '2 manual round trips, single-edit and iterative search')
