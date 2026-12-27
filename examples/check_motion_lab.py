"""Optional Chromium regression of motion lab sampling, coverage and window exports."""
import argparse
import bisect
import csv
import math
from pathlib import Path
import unittest

from playwright.sync_api import sync_playwright

SAMPLE_COLUMNS = ['time_s', 'point_x_m', 'point_y_m', 'center_x_m', 'center_y_m',
                  'distance_m', 'radius_m', 'contact']
WINDOW_COLUMNS = ['window', 'start_s', 'stop_s', 'duration_s', 'rms_velocity_m_s',
                  'rms_acceleration_m_s2', 'rms_jerk_m_s3']
COVERAGE_COLUMNS = ['scene', 'radius_m', 'period_s', 'intersects', 'contact_lower_s',
                    'contact_upper_s', 'coverage_lower', 'coverage_upper']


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

    def samples(self, rows, scene, period, radius, offset=None):
        duration = scene['duration']
        if offset is None:
            times = [i*period for i in range(math.ceil(duration/period))] + [duration]
        else:
            times = [offset+i*period for i in range(math.ceil(duration/period)+1)
                     if offset+i*period <= duration]
        self.assertEqual(len(rows), len(times))
        for row, time in zip(rows, times):
            x, y = [position(table, time) for table in scene['commands']]
            cx, cy = [q+time*(v+a*time/2) for q, v, a in
                      zip(scene['center'], scene['velocity'], scene['acceleration'])]
            distance = math.hypot(x-cx, y-cy)
            for key, expected in zip(SAMPLE_COLUMNS[:-1], (time, x, y, cx, cy, distance, radius)):
                self.close_number(row[key], expected)
            self.assertEqual(int(row['contact']), int(distance <= radius))

    def coverage(self, rows, data):
        """Compare analytic coverage with independent point evaluations on shifted grids."""
        self.assertEqual(len(rows), 930)
        checked = set()
        for scene in data['scenes']:
            for period in data['periods']:
                nearest = []
                # One distance sweep per offset serves every radius. Midpoints avoid
                # giving isolated contacts at exact multiples of a period extra mass.
                n = 512
                for i in range(n):
                    offset = period*(i+.5)/n
                    best = math.inf
                    for k in range(math.ceil(scene['duration']/period)):
                        t = offset+k*period
                        if t > scene['duration']:
                            break
                        rel = [position(table,t)-c-t*(v+t*a/2) for table,c,v,a in zip(
                            scene['commands'],scene['center'],scene['velocity'],scene['acceleration'])]
                        best = min(best,math.hypot(*rel))
                    nearest.append(best)
                nearest.sort()
                group = [r for r in rows if r['scene']==scene['name'] and float(r['period_s'])==period]
                self.assertEqual([float(r['radius_m']) for r in group],data['radii'])
                for r in group:
                    radius = float(r['radius_m'])
                    checked.add((r['scene'],radius,period))
                    lo, hi = float(r['coverage_lower']), float(r['coverage_upper'])
                    a, b = float(r['contact_lower_s']), float(r['contact_upper_s'])
                    self.assertTrue(0 <= lo <= hi <= 1 and hi-lo < 1e-12)
                    self.assertTrue(0 <= a <= b <= scene['duration']+1e-12 and b-a < 1e-12)
                    self.assertEqual(int(r['intersects']),int(scene['distance'] <= radius))
                    self.assertAlmostEqual(bisect.bisect_right(nearest,radius)/n,lo,delta=3/n)
        self.assertEqual(len(checked),len(rows))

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
        # Keep a real click for the first transition. Read the subsequent
        # synchronous updates in one trip to the browser for long traces.
        read = """(button, count) => {
            const get = id => document.getElementById(id)
            const band = get('windowBand')
            return Array.from({length: count}, (_, i) => {
                if (i) button.click()
                const rms = ['windowVelocity', 'windowAcceleration', 'windowJerk']
                    .map(id => get(id).textContent)
                return [get('windowCount').textContent, band.x.baseVal.value,
                        band.width.baseVal.value, rms]
            })
        }"""
        next_button = page.locator('#nextWindow')
        frames = next_button.evaluate(read, 1)
        if len(rows)>1:
            next_button.click()
            frames.extend(next_button.evaluate(read, len(rows)-1))
        self.assertEqual(len(frames), len(rows))
        for i, (label, left, width, rms) in enumerate(frames):
            self.assertEqual(label, f'{i+1} / {len(rows)}')
            self.assertAlmostEqual(left, markers[i], delta=.0001)
            self.assertAlmostEqual(left + width, markers[i+1], delta=.0001)
            for value, key in zip(rms, WINDOW_COLUMNS[4:]):
                self.assertAlmostEqual(float(value.split()[0]), float(rows[i][key]), delta=.00005001)
        self.assertTrue(page.locator('#nextWindow').is_disabled())
        if len(rows) > 1:
            page.locator('#previousWindow').click()
            self.assertEqual(page.locator('#windowCount').text_content(), f'{len(rows)-1} / {len(rows)}')
        # Range inputs may canonicalize high-precision decimal strings.
        page.locator('#clock').press('End')
        self.close_number(page.locator('#clock').input_value(), scene['duration'])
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
            # The exported document must work without a base URL or file access.
            page.set_content(filename.read_text(encoding='utf-8'))
            data = page.locator('#scene-data').evaluate('(node) => JSON.parse(node.textContent)')
            self.assertEqual(len(data['scenes']), 5)
            self.assertEqual(len(data['periods']), 6)
            coverage = self.download(page, '#downloadCoverage', COVERAGE_COLUMNS, output)
            self.coverage(coverage, data)
            downloads += 1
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
                    page.locator('#offsetHalf').click()
                    shifted = self.download(page, '#downloadShifted', SAMPLE_COLUMNS, output)
                    self.samples(shifted, scene, period, radius, offset=period/2)
                    self.assertEqual(page.locator('#timeStrip .point.hit').count(),
                                     sum(int(r['contact']) for r in shifted))
                    page.locator('#jumpShifted').click()
                    best = min(shifted,key=lambda r:float(r['distance_m']))
                    self.assertEqual(page.locator('#seconds').inner_text().split()[0],
                                     f"{float(best['time_s']):.3f}")
                    page.locator('#offsetReset').click()
                    if i==4 and period==1:
                        self.assertEqual(page.locator('#coverage').inner_text(), '26.79%')
                        self.assertEqual(page.locator('#timeStrip .point.hit').count(), 2)
                        self.assertEqual(page.locator('#timeStrip i').count(), 2)
                    downloads += 3
                    sample_count += len(samples)
                    window_count += len(windows)
            self.assertEqual(downloads, 91)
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
