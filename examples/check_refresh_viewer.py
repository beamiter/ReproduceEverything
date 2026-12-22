"""Optional headless Chromium regression of an offline replay refresh viewer."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import re

from playwright.sync_api import sync_playwright

ARMS = ('per', 'random', 'cycle', 'omit')
SEEDS = [9622, *range(9628, 9652)]
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ARROWS = ('↑', '↓', '←', '→')
CELLS = [(r, c) for c in range(1, 10) for r in range(1, 9)
         if (r, c) not in ((7, 9), (8, 9))]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_results(directory):
    path = directory / 'results.csv'
    if path.exists():
        stream = path.open(newline='')
    else:
        stream = gzip.open(directory / 'results.csv.gz', 'rt', newline='')
    with stream:
        rows = list(csv.DictReader(stream))
    index = {(int(r['seed']), r['arm'], int(r['updates'])): r for r in rows}
    require(len(index) == len(rows), 'Duplicate CSV records')
    require({k[0] for k in index} == set(SEEDS), 'Unexpected study seeds')
    return index


def trace(actions, start):
    policy = dict(zip(CELLS, map(int, actions)))
    require(len(actions) == len(CELLS), 'Wrong CSV action count')
    path, seen = [start], {start}
    for _ in range(72):
        dr, dc = DIRECTIONS[policy[path[-1]] - 1]
        cell = (max(1, min(8, path[-1][0] + dr)), max(1, min(9, path[-1][1] + dc)))
        path.append(cell)
        if cell == (8, 9):
            return path, 'success'
        if cell == (7, 9):
            return path, 'trap'
        if cell in seen:
            return path, 'cutoff'
        seen.add(cell)
    return path, 'cutoff'


def aggregate_check(page, data):
    snapshot = page.locator('#aggregate [data-arm]').evaluate_all(
        '(rows) => rows.map(r=>({arm:r.dataset.arm,perfect:Number(r.dataset.perfectChecks),'
        'total:Number(r.dataset.totalChecks),zero:Number(r.dataset.zeroChecks)}))')
    require({r['arm'] for r in snapshot} == {'per', 'random', 'cycle'}, 'Wrong aggregate arms')
    for shown in snapshot:
        rows = [r for (seed, arm, update), r in data.items()
                if 9628 <= seed <= 9651 and arm == shown['arm'] and 5240 <= update <= 9000]
        require(len(rows) == 24 * len(range(5240, 9001, 20)), 'Incomplete confirmation cohort')
        expected = dict(arm=shown['arm'], perfect=sum(int(r['shortest']) == 70 for r in rows),
                        total=len(rows), zero=sum(int(r['successes']) == 0 for r in rows))
        require(shown == expected, f'Wrong confirmation aggregate {shown["arm"]}')



def chart_check(page, data, seed, update):
    paths = page.locator('#chart path[data-arm]').evaluate_all(
        '(els)=>els.map(e=>({arm:e.dataset.arm,series:e.dataset.series,d:e.getAttribute("d")}))')
    arms = ARMS if seed == 9622 else ARMS[:-1]
    require([p['arm'] for p in paths] == list(arms), 'Wrong timeline arms')
    for path in paths:
        expected = [[u, int(r['shortest'])] for (s, arm, u), r in sorted(data.items())
                    if s == seed and arm == path['arm']]
        require(json.loads(path['series']) == expected, 'Timeline series differs from CSV')
        coordinates = [float(x) for x in re.findall(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?', path['d'])]
        wanted = [v for u, n in expected for v in (45 + (u-4500)/4500*980, 245 - n/70*227)]
        require(len(coordinates) == len(wanted) and
                all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(coordinates, wanted)),
                'Timeline geometry differs from CSV')
    dots = page.locator('#chart circle[data-arm]').evaluate_all(
        '(els)=>els.map(e=>({arm:e.dataset.arm,u:Number(e.dataset.updates),'
        'n:Number(e.dataset.shortest),x:Number(e.getAttribute("cx")),y:Number(e.getAttribute("cy"))}))')
    require([d['arm'] for d in dots] == list(arms), 'Wrong timeline markers')
    for dot in dots:
        n = int(data[seed, dot['arm'], update]['shortest'])
        require(dot['u'] == update and dot['n'] == n and
                math.isclose(dot['x'], 45 + (update-4500)/4500*980, abs_tol=1e-9) and
                math.isclose(dot['y'], 245-n/70*227, abs_tol=1e-9), 'Wrong selected timeline point')

def panels_check(page, data, seed, update, routes=False):
    panels = page.locator('#policies [data-arm]').evaluate_all(
        '(panels) => panels.map(p=>({arm:p.dataset.arm,metrics:{...p.dataset},'
        'cells:[...p.querySelectorAll(".cell")].map(c=>({row:Number(c.dataset.row),'
        'col:Number(c.dataset.col),arrow:c.querySelector("strong").textContent,'
        'disabled:c.disabled,classes:c.className}))}))')
    arms = ARMS if seed == 9622 else ARMS[:-1]
    require([p['arm'] for p in panels] == list(arms), 'Wrong policy arms')
    for panel in panels:
        record = data[seed, panel['arm'], update]
        for attr, column in (('shortest', 'shortest'), ('successes', 'successes'), ('cutoff', 'cutoff'),
                             ('exitAction', 'exit_action'), ('exitDraws', 'exit_draws'), ('exitAge', 'exit_age')):
            require(int(panel['metrics'][attr]) == int(record[column]), f'Wrong {column} display')
        require(math.isclose(float(panel['metrics']['qMae']), float(record['q_mae']), rel_tol=1e-12),
                'Wrong Q error display')
        actions = dict(zip(CELLS, map(int, record['actions'])))
        require(len(panel['cells']) == 72, 'Wrong policy grid size')
        outcomes = {}
        for cell in panel['cells']:
            point = cell['row'], cell['col']
            if point not in actions:
                require(cell['disabled'], 'Enabled terminal cell')
                continue
            path, outcome = trace(record['actions'], point)
            require(cell['arrow'] == ARROWS[actions[point] - 1], 'Wrong action')
            require(outcome in cell['classes'].split(), 'Wrong cell outcome')
            outcomes.setdefault('success' if outcome == 'success' else 'failure', point)
        if routes:
            for point in outcomes.values():
                page.locator(f'#policies [data-arm="{panel["arm"]}"] '
                             f'.cell[data-row="{point[0]}"][data-col="{point[1]}"]').click()
                for arm in arms:
                    target = page.locator(f'#policies [data-arm="{arm}"]')
                    path, outcome = trace(data[seed, arm, update]['actions'], point)
                    require(target.locator('.routebox > div').inner_text()
                            == ' → '.join(f'({r},{c})' for r, c in path), 'Wrong route path')
                    label = target.locator('.routebox > b').inner_text()
                    prefix = {'success': '到达目标', 'trap': '进入陷阱', 'cutoff': '循环'}[outcome]
                    require(label.startswith(prefix), 'Wrong route label')
    return len(panels)


def check(directory, html, chromium):
    data = read_results(directory)
    errors, external = [], []
    checked = 0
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
            page.goto(html.as_uri(), wait_until='load')
            require(page.locator('#seed').input_value() == '9622', 'Wrong default seed')
            slider = page.locator('#updates')
            require(slider.input_value() == '6000', 'Wrong default checkpoint')
            require([slider.get_attribute(k) for k in ('min', 'max', 'step')] == ['4500', '9000', '20'],
                    'Wrong checkpoint slider bounds')
            require(page.locator('#seed option').evaluate_all('(els)=>els.map(e=>Number(e.value))')
                    == SEEDS, 'Wrong seed choices')
            aggregate_check(page, data)
            for seed in SEEDS:
                page.locator('#seed').select_option(str(seed))
                for update in ((4500, 5240, 6000, 9000) if seed in (9622, 9628, 9651) else (6000,)):
                    slider.fill(str(update))
                    slider.dispatch_event('input')
                    require(str(update) in page.locator('#checkpoint').inner_text().replace(',', ''),
                            'Wrong displayed checkpoint')
                    chart_check(page, data, seed, update)
                    checked += panels_check(page, data, seed, update, routes=seed in (9622, 9628, 9651))
            page.locator('#chart').focus()
            page.keyboard.press('Home')
            require(slider.input_value() == '4500' and page.locator('#previous').is_disabled(),
                    'Timeline Home or previous boundary failed')
            page.keyboard.press('ArrowRight')
            require(slider.input_value() == '4520', 'Timeline arrow navigation failed')
            page.locator('#next').click()
            require(slider.input_value() == '4540', 'Next checkpoint button failed')
            page.locator('#chart').focus()
            page.keyboard.press('End')
            require(slider.input_value() == '9000' and page.locator('#next').is_disabled(),
                    'Timeline End or next boundary failed')
            chart_check(page, data, 9651, 9000)
            aggregate_check(page, data)
            for width in (320, 390, 820, 1366):
                page.set_viewport_size(dict(width=width, height=1100))
                require(page.evaluate('document.documentElement.scrollWidth <= innerWidth'),
                        f'Horizontal overflow at {width}px')
                for selector in ('#seed', '#updates', '#chart', '#policies'):
                    box = page.locator(selector).bounding_box()
                    require(box and box['x'] >= 0 and box['x'] + box['width'] <= width + 1,
                            f'{selector} outside {width}px viewport')
            require(not external, f'External requests {external}')
            require(not errors, f'Page errors {errors}')
        finally:
            browser.close()
    print(f'Checked {checked} rendered policies, all 25 seeds, confirmation aggregates, '
          'checkpoint slider, routes and four widths; no external requests or page errors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('html', type=Path)
    parser.add_argument('--chromium')
    args = parser.parse_args()
    check(args.directory.resolve(), args.html.resolve(), args.chromium)
