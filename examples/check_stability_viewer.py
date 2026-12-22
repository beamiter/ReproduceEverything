"""Optional headless Chromium checks of a generated offline stability viewer."""
import argparse
import csv
import math
from pathlib import Path
import re

from playwright.sync_api import sync_playwright

DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ARROWS = ('↑', '↓', '←', '→')
LABELS = {'success': '到达目标', 'trap': '落入陷阱'}
COLUMNS = ('up', 'down', 'left', 'right')


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def route(policy, start):
    """Replay CSV actions independently, with the viewer's first-repeat marker."""
    path, seen = [start], {start}
    for _ in range(16):
        row = policy[path[-1]]
        dr, dc = DIRECTIONS[int(row['action']) - 1]
        next_cell = (max(1, min(4, path[-1][0] + dr)),
                     max(1, min(4, path[-1][1] + dc)))
        path.append(next_cell)
        if next_cell in ((4, 4), (2, 2)):
            return path, 'success' if next_cell == (4, 4) else 'trap'
        if next_cell in seen:
            return path, 'cutoff'
        seen.add(next_cell)
    return path, 'cutoff'


def read_tables(directory):
    tables = {}
    for name in ('summary', 'policy'):
        with (directory / (name + '.csv')).open(newline='') as stream:
            tables[name] = list(csv.DictReader(stream))
    return tables


def key(row):
    return int(row['seed']), float(row['alpha']), int(row['updates']), row['schedule']


def check_viewer(directory, filename, chromium):
    tables = read_tables(directory)
    summaries = {key(row): row for row in tables['summary']}
    policies = {}
    for row in tables['policy']:
        policies.setdefault(key(row), {})[int(row['row']), int(row['col'])] = row
    errors, external = [], []
    successes = failures = selections = 0
    with sync_playwright() as playwright:
        options = dict(headless=True)
        if chromium:
            options['executable_path'] = chromium
        browser = playwright.chromium.launch(**options)
        page = browser.new_page(viewport=dict(width=1366, height=1100), offline=True)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: external.append(request.url)
                if re.match(r'^(https?|wss?)://', request.url) else None)
        try:
            page.goto(filename.as_uri(), wait_until='load')
            require([page.locator('#' + field).input_value() for field in ('seed', 'alpha', 'updates')]
                    == ['9602', '0.6', '1200'], 'Wrong initial selection')
            page.locator('[data-schedule="step"] .timeline button').first.click()
            require(page.locator('#updates').input_value() == '600', 'Timeline did not select first checkpoint')
            require(page.locator('.timeline button:first-child[aria-pressed="true"]').count() == 2,
                    'Panels did not move to the same checkpoint')
            combinations = sorted({k[:3] for k in summaries})
            # Check the default before exercising every recorded combination.
            combinations.remove((9602, .6, 1200))
            combinations.insert(0, (9602, .6, 1200))
            for seed, alpha, updates in combinations:
                page.locator('#seed').select_option(str(seed))
                page.locator('#alpha').select_option(f'{alpha:g}')
                page.locator('#updates').select_option(str(updates))
                for schedule in ('constant', 'step'):
                    panel = page.locator(f'#compare > [data-schedule="{schedule}"]')
                    row = summaries[seed, alpha, updates, schedule]
                    policy = policies[seed, alpha, updates, schedule]
                    expected = [f"{row['shortest']}/14", f"{row['successes']}/14", row['cutoff']]
                    require(panel.locator('.stats b').all_text_contents() == expected,
                            f'Wrong statistics for {seed, alpha, updates, schedule}')
                    timeline = panel.locator('.timeline b').all_text_contents()
                    expected = [summaries[seed, alpha, u, schedule]['shortest'] + '/14'
                                for u in (600, 900, 1200, 1800, 2400)]
                    require(timeline == expected, 'Wrong checkpoint timeline')
                    buttons = panel.locator('.cell:enabled').evaluate_all(
                        """cells => cells.map(c => [Number(c.dataset.row), Number(c.dataset.col),
                        c.querySelector('strong').textContent, Array.from(c.classList)])""")
                    displayed = {(r, c): (arrow, classes) for r, c, arrow, classes in buttons}
                    require(len(buttons) == 14 and displayed.keys() == policy.keys(), 'Wrong grid coordinates')
                    for cell, record in policy.items():
                        path, outcome = route(policy, cell)
                        arrow, classes = displayed[cell]
                        require(arrow == ARROWS[int(record['action']) - 1], f'Wrong action at {cell}')
                        require(outcome in classes, f'Wrong outcome at {cell}')
                    # Select one success and one failure when each exists.
                    chosen = {}
                    for cell in sorted(policy):
                        outcome = route(policy, cell)[1]
                        chosen.setdefault('success' if outcome == 'success' else 'failure', cell)
                    for category, cell in chosen.items():
                        panel.locator(f'.cell[data-row="{cell[0]}"][data-col="{cell[1]}"]').click()
                        for other in ('constant', 'step'):
                            target = page.locator(f'#compare > [data-schedule="{other}"]')
                            current = policies[seed, alpha, updates, other]
                            path, outcome = route(current, cell)
                            expected_path = ' → '.join(f'({r},{c})' for r, c in path)
                            require(target.locator('.routebox > div').first.inner_text() == expected_path,
                                    f'Wrong route for {seed, alpha, updates, other, cell}')
                            label = target.locator('.routebox > b').inner_text()
                            require(label == LABELS.get(outcome, '循环 · 16 步内无法到达目标')
                                    or outcome == 'cutoff' and label == '16 步截止', 'Wrong route label')
                            record = current[cell]
                            detail = target.locator('.detail').inner_text()
                            actual_q = [float(v) for v in detail.splitlines()[0].split('=')[1].split('/')]
                            require(all(math.isclose(a, float(record['q_' + c]), abs_tol=.00000501)
                                        for a, c in zip(actual_q, COLUMNS)), 'Wrong displayed Q values')
                            counts = [int(v) for v in detail.splitlines()[1].split('=')[1].split('/')]
                            require(counts == [int(record['n_' + c]) for c in COLUMNS], 'Wrong sample counts')
                            marked = target.locator('.cell.route').evaluate_all(
                                '(cells) => cells.map(c => [Number(c.dataset.row), Number(c.dataset.col)])')
                            require({tuple(c) for c in marked} == set(path), 'Wrong route highlighting')
                        successes += category == 'success'
                        failures += category == 'failure'
                for i, (lo, hi) in enumerate(((9604, 9615), (9601, 9603))):
                    cohort = page.locator('#cohorts > div').nth(i)
                    bars = cohort.locator('.bar').evaluate_all(
                        '(xs) => xs.map(x => [x.title, x.getBoundingClientRect().height])')
                    require(len(bars) == 30, 'Missing histogram bars')
                    perfect = [sum(int(r['shortest']) == 14 for k, r in summaries.items()
                                   if lo <= k[0] <= hi and k[1:] == (alpha, updates, schedule))
                               for schedule in ('constant', 'step')]
                    shown = cohort.locator('.counts').inner_text()
                    require(f'固定 {perfect[0]}/{hi-lo+1}，分段 {perfect[1]}/{hi-lo+1}' in shown,
                            'Wrong perfect-policy cohort counts')
                    for count in range(15):
                        for j, schedule in enumerate(('constant', 'step')):
                            n = sum(int(r['shortest']) == count for k, r in summaries.items()
                                    if lo <= k[0] <= hi and k[1:] == (alpha, updates, schedule))
                            title, height = bars[2 * count + j]
                            require(title.endswith(f' · {count}/14 最短路 · {n} 个种子'), 'Wrong cohort bin')
                            # Chromium lays out fractional heights in units of 1/64 CSS pixel.
                            require(math.isclose(height, n / (hi - lo + 1) * 85, abs_tol=1/64),
                                    f'Wrong histogram height for {title}: {height}')
                selections += 1
            require(successes and failures, 'Dataset did not exercise success and failure selections')
            for width in (320, 390, 820, 1366):
                page.set_viewport_size(dict(width=width, height=1000))
                require(page.evaluate('document.documentElement.scrollWidth <= innerWidth'),
                        f'Horizontal overflow at {width}px')
                for selector in ('#seed', '#alpha', '#updates', '#compare', '#cohorts'):
                    box = page.locator(selector).bounding_box()
                    require(box and box['x'] >= 0 and box['x'] + box['width'] <= width + 1,
                            f'{selector} outside viewport at {width}px')
            require(not errors, f'Browser errors: {errors}')
            require(not external, f'External requests: {external}')
        finally:
            browser.close()
    print(f'Checked {selections} selections, both schedules, {successes} success and '
          f'{failures} failure selections, four viewport widths; no external requests or page errors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('html', type=Path)
    parser.add_argument('--chromium')
    args = parser.parse_args()
    check_viewer(args.directory.resolve(), args.html.resolve(), args.chromium)
