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


class DriveLabCheck(unittest.TestCase):
    def check_correction(self, page, reader, choice, phase, delayed=False):
        setting = 'delay_s' if delayed else 'trim_start_s'
        other = 'calibrated_' if delayed else 'biased_'
        columns = ['scene', 'bias_deg', 't_s', 'distance_m', 'speed_m_s', 'acceleration_m_s2',
                   'steer_rad', setting, 'trim_rad']
        fields = ('x_m', 'y_m', 'heading_rad')
        for prefix in ('', other, 'corrected_'):
            columns.extend(prefix + k for k in fields)
        self.assertEqual(reader.fieldnames, columns + [other+'error_m', 'error_m'])
        rows = list(reader)
        self.assertEqual(len(rows), 321)
        trims = [float(rows[40*i]['trim_rad']) for i in range(8)]
        self.assertTrue(all(abs(angle) <= math.radians(6.) for angle in trims))
        if delayed:
            self.assertEqual(trims[:phase], [0.] * phase)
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
            self.assertEqual(float(row['trim_rad']), trims[min(i // 40, 7)])
            for prefix, path in (('', baseline), (other, comparison), ('corrected_', corrected)):
                self.assertLess(math.dist(path[i], [float(row[prefix + k]) for k in fields]), 1e-10)
            before.append(math.dist(baseline[i][:2], comparison[i][:2]))
            self.assertAlmostEqual(float(row[other+'error_m']), before[-1], delta=1e-10)
            errors.append(math.dist(baseline[i][:2], corrected[i][:2]))
            self.assertAlmostEqual(float(row['error_m']), errors[i], delta=1e-10)
        if delayed:
            self.assertLess(sum(x*x for x in errors), sum(x*x for x in before))
            for key, distances in (('#before', before), ('#after', errors)):
                rms = math.sqrt(sum(x*x for x in distances[1:])/320)
                self.assertAlmostEqual(float(page.locator(key).text_content().split()[0]),
                                       rms, delta=.000501)
            for key, path in (('#yawBefore', comparison), ('#yawAfter', corrected)):
                turn = math.remainder(path[-1][2] - baseline[-1][2], math.tau)
                self.assertEqual(page.locator(key).inner_text(), f'{abs(math.degrees(turn)):.2f}°')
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
        return errors[-1]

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

    def check_page(self, filename, output):
        errors, requests = [], []
        with sync_playwright() as playwright:
            browser = playwright.firefox.launch()
            page = browser.new_page(offline=True)
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.on('request', lambda req: requests.append(req.url))
            page.goto(filename.resolve().as_uri())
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
                        for phase in range((1, 1, 8, 4)[mode]):
                            if mode == 2:
                                phases.nth(phase).click()
                            if mode == 3:
                                page.locator('#delays button').nth(phase).click()
                            with page.expect_download() as event:
                                page.locator('#download').click()
                            download = event.value
                            with download.path().open(encoding='utf-8-sig', newline='') as file:
                                reader = csv.DictReader(file)
                                if mode == 3:
                                    self.check_correction(page, reader, choice, phase+1, delayed=True)
                                elif mode == 2:
                                    costs.append(self.check_correction(page, reader, choice, phase))
                                else:
                                    self.check_csv(page, reader, mode == 1, choice)
                            if output:
                                download.save_as(output / Path(download.suggested_filename).name)
                        if mode == 2:
                            self.assertEqual(selected, costs.index(min(costs)))
                            page.locator('#best').click()
                            self.assertEqual(phases.nth(selected).get_attribute('aria-pressed'), 'true')
            page.locator('#schedule button').nth(6).click()
            self.assertEqual(page.locator('#time').input_value(), '240')
            self.assertEqual(page.locator('#schedule button').nth(6).get_attribute('aria-current'), 'true')
            page.locator('#mode button').first.click()
            self.assertTrue(page.locator('#recoveryPanel').is_hidden())
            self.assertTrue(page.locator('#yawStats').is_hidden())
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
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True)
    DriveLabCheck().check_page(args.html, args.output)
    print('Drive lab passed with 249 downloads and 79,929 rows')
