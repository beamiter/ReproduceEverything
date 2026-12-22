"""Optional Chromium regression of a generated motion lab and both CSV exports."""
import argparse
import csv
import math
from pathlib import Path
import unittest

from playwright.sync_api import sync_playwright

SAMPLE_COLUMNS = ['time_s', 'point_x_m', 'point_y_m', 'center_x_m', 'center_y_m',
                  'distance_m', 'radius_m', 'contact']
WINDOW_COLUMNS = ['window', 'start_s', 'stop_s', 'duration_s', 'rms_velocity_m_s',
                  'rms_acceleration_m_s2', 'rms_jerk_m_s3']


def position(table, time):
    row = next(row for row in reversed(table) if row[0] <= time)
    start, x, v, a, j = row
    h = time - start
    return x + v*h + a*h*h/2 + j*h*h*h/6


def window_rms(commands, start, stop):
    """Integrate squared derivatives with exact-degree three-node quadrature."""
    totals = [0., 0., 0.]
    nodes = (-math.sqrt(3/5), 0., math.sqrt(3/5))
    weights = (5/9, 8/9, 5/9)
    for table in commands:
        for row, following in zip(table, table[1:]):
            lo, hi = max(start, row[0]), min(stop, following[0])
            if hi <= lo:
                continue
            _, _, velocity, acceleration, jerk = row
            for node, weight in zip(nodes, weights):
                time = (hi+lo)/2 + node*(hi-lo)/2
                h = time-row[0]
                derivatives = (velocity+acceleration*h+jerk*h*h/2, acceleration+jerk*h, jerk)
                for i, value in enumerate(derivatives):
                    totals[i] += weight*(hi-lo)/2*value*value
    return [math.sqrt(value/(stop-start)) for value in totals]


class MotionLabCheck(unittest.TestCase):
    def close_number(self, actual, expected):
        self.assertTrue(math.isclose(float(actual), expected, rel_tol=2e-10, abs_tol=2e-10),
                        (actual, expected))

    def download(self, page, button, columns, output):
        with page.expect_download() as event:
            page.locator(button).click()
        download = event.value
        with download.path().open(encoding='utf-8-sig', newline='') as file:
            reader = csv.DictReader(file)
            self.assertEqual(reader.fieldnames, columns)
            rows = list(reader)
        self.assertTrue(all(None not in row and None not in row.values() for row in rows))
        if output:
            download.save_as(output / Path(download.suggested_filename).name)
        return rows

    def samples(self, rows, scene, period, radius):
        duration = scene['duration']
        times = [i*period for i in range(math.ceil(duration/period))] + [duration]
        self.assertEqual(len(rows), len(times))
        for row, time in zip(rows, times):
            x, y = [position(table, time) for table in scene['commands']]
            cx, cy = [q+time*(v+a*time/2) for q, v, a in
                      zip(scene['center'], scene['velocity'], scene['acceleration'])]
            distance = math.hypot(x-cx, y-cy)
            for key, expected in zip(SAMPLE_COLUMNS[:-1], (time, x, y, cx, cy, distance, radius)):
                self.close_number(row[key], expected)
            self.assertEqual(int(row['contact']), int(distance <= radius))

    def windows(self, page, rows, scene, samples):
        self.assertEqual(len(rows), len(samples)-1)
        for i, (row, a, b) in enumerate(zip(rows, samples, samples[1:])):
            lo, hi = float(a['time_s']), float(b['time_s'])
            self.assertEqual(int(row['window']), i+1)
            expected = [lo, hi, hi-lo, *window_rms(scene['commands'], lo, hi)]
            for key, value in zip(WINDOW_COLUMNS[1:], expected):
                self.close_number(row[key], value)
        # The slider and window navigation should select the same interval at edges.
        page.locator('#rewind').click()
        self.assertTrue(page.locator('#previousWindow').is_disabled())
        markers = page.locator('#graph > circle').evaluate_all(
            '(dots) => dots.map(dot => dot.cx.baseVal.value)')
        self.assertEqual(len(markers), len(samples))
        for i, row in enumerate(rows):
            self.assertEqual(page.locator('#windowCount').text_content(), f'{i+1} / {len(rows)}')
            left, width = page.locator('#windowBand').evaluate(
                '(band) => [band.x.baseVal.value, band.width.baseVal.value]')
            self.assertAlmostEqual(left, markers[i], delta=.0001)
            self.assertAlmostEqual(left + width, markers[i+1], delta=.0001)
            for element, key in zip(('windowVelocity', 'windowAcceleration', 'windowJerk'), WINDOW_COLUMNS[4:]):
                shown = float(page.locator('#'+element).text_content().split()[0])
                self.assertAlmostEqual(shown, float(row[key]), delta=.00005001)
            if i+1 < len(rows):
                page.locator('#nextWindow').click()
        self.assertTrue(page.locator('#nextWindow').is_disabled())
        if len(rows) > 1:
            page.locator('#previousWindow').click()
            self.assertEqual(page.locator('#windowCount').text_content(), f'{len(rows)-1} / {len(rows)}')
        page.locator('#clock').fill(str(scene['duration']))
        page.locator('#clock').dispatch_event('input')
        self.assertEqual(page.locator('#windowCount').text_content(), f'{len(rows)} / {len(rows)}')

    def check_page(self, filename, output, chromium=None):
        errors, requests = [], []
        downloads = sample_count = window_count = 0
        with sync_playwright() as playwright:
            options = {'executable_path': str(chromium)} if chromium else {'channel': 'chrome'}
            browser = playwright.chromium.launch(headless=True, **options)
            page = browser.new_page(offline=True)
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.on('request', lambda request: requests.append(request.url))
            page.goto(filename.resolve().as_uri())
            data = page.locator('#scene-data').evaluate('(node) => JSON.parse(node.textContent)')
            self.assertEqual(len(data['scenes']), 4)
            self.assertEqual(len(data['periods']), 6)
            for i, scene in enumerate(data['scenes']):
                page.locator('#tabs button').nth(i).click()
                for k, period in enumerate(data['periods']):
                    page.locator('#periods button').nth(k).click()
                    for width in (320, 390, 820, 1366):
                        page.set_viewport_size({'width': width, 'height': 900})
                        self.assertEqual(page.evaluate('document.documentElement.scrollWidth'), width)
                    radius = data['radii'][int(page.locator('#radius').input_value())]
                    samples = self.download(page, '#download', SAMPLE_COLUMNS, output)
                    self.samples(samples, scene, period, radius)
                    windows = self.download(page, '#downloadWindows', WINDOW_COLUMNS, output)
                    self.windows(page, windows, scene, samples)
                    downloads += 2
                    sample_count += len(samples)
                    window_count += len(windows)
            self.assertEqual(downloads, 48)
            self.assertFalse(errors)
            self.assertFalse([url for url in requests if url.startswith(('http:', 'https:'))])
            browser.close()
        return downloads, sample_count, window_count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    parser.add_argument('--chromium', type=Path, help='use this Chromium executable instead of installed Chrome')
    parser.add_argument('--output', type=Path, help='optional new directory for checked CSV files')
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True)
    downloads, samples, windows = MotionLabCheck().check_page(args.html, args.output, args.chromium)
    print(f'Motion lab passed with {downloads} downloads, {samples} sample rows and {windows} window rows')
