"""Optional CSV-backed browser regression of the offline grid scale viewer."""
import argparse
import csv
from pathlib import Path
import re

from playwright.sync_api import sync_playwright

LAYOUTS = ('4x4-center', '4x4-gate', '5x6-center', '5x6-gate', '8x9-center', '8x9-gate')
BUDGETS = (600, 900, 1200, 1800, 2400)
ARROWS = ('↑', '↓', '←', '→')
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def geometry(layout):
    size, kind = layout.split('-')
    height, width = map(int, size.split('x'))
    trap = ((height + 1) // 2, (width + 1) // 2) if kind == 'center' else (height - 1, width)
    return height, width, trap


def policy(row):
    height, width, trap = geometry(row['layout'])
    cells = [(r, c) for c in range(1, width + 1) for r in range(1, height + 1)
             if (r, c) not in (trap, (height, width))]
    require(len(row['actions']) == len(cells), 'Wrong CSV action coverage')
    return dict(zip(cells, map(int, row['actions'])))


def trace(row, start):
    actions = policy(row)
    height, width, trap = geometry(row['layout'])
    path, seen = [start], {start}
    for _ in range(height * width):
        dr, dc = DIRECTIONS[actions[path[-1]] - 1]
        cell = max(1, min(height, path[-1][0] + dr)), max(1, min(width, path[-1][1] + dc))
        path.append(cell)
        if cell == (height, width):
            return path, 'success'
        if cell == trap:
            return path, 'trap'
        if cell in seen:
            return path, 'cutoff'
        seen.add(cell)
    return path, 'cutoff'


def rows_from(directory):
    with (directory / 'summary.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if 9616 <= int(row['seed']) <= 9627]
    require(rows and {int(row['seed']) for row in rows} == set(range(9616, 9628)),
            'Expected twelve scale-study seeds')
    index = {(r['layout'], int(r['seed']), float(r['alpha']), r['schedule'], int(r['updates'])): r
             for r in rows}
    require(len(index) == len(rows), 'Duplicate scale CSV records')
    return index



def actual_updates(layout, basis, budget):
    height, width, _ = geometry(layout)
    return budget * ((height * width - 2) // 14 if basis == 'draws' else 1)


def check_overview(page, index, basis, alpha, budget):
    rows = page.locator('#overview tr[data-layout]').evaluate_all(
        '(rows) => rows.map(r => ({layout:r.dataset.layout, updates:r.dataset.updates, '
        'counts:{...r.dataset}, shown:[...r.querySelectorAll(".score b")].map(b=>b.textContent), '
        'rates:[...r.querySelectorAll(".score-meta")].map(t=>parseFloat(t.textContent.split(" ")[1]))}))')
    require({r['layout'] for r in rows} == set(LAYOUTS), 'Missing overview layouts')
    for row in rows:
        layout = row['layout']
        updates = actual_updates(layout, basis, budget)
        require(int(row['updates']) == updates, f'Wrong actual update budget for {layout}')
        expected_shown = []
        expected_rates = []
        for schedule in ('constant', 'step', 'scaled'):
            cohort = [r for k, r in index.items()
                      if k[0] == layout and k[2:] == (alpha, schedule, updates)]
            if not cohort:
                continue
            require(len(cohort) == 12, 'Wrong cohort size')
            expected = sum(int(r['shortest']) == len(policy(r)) for r in cohort)
            attribute = 'perfect' + schedule.capitalize()
            require(int(row['counts'][attribute]) == expected,
                    f'Wrong perfect count for {layout}/{schedule}')
            expected_shown.append(f'{expected}/12')
            expected_rates.append(100 * sum(int(r['shortest']) for r in cohort) / (12 * len(policy(cohort[0]))))
        require(row['shown'] == expected_shown, f'Wrong visible perfect counts {layout}')
        require(len(row['rates']) == len(expected_rates) and all(
            abs(shown-exact) <= .05001 for shown, exact in zip(row['rates'], expected_rates)),
            f'Wrong shortest path percentages {layout}')


def check_policies(page, index, layout, seed, basis, alpha, budget):
    updates = actual_updates(layout, basis, budget)
    schedules = page.locator('#policies [data-schedule]').evaluate_all(
        '(panels) => panels.map(p => p.dataset.schedule)')
    expected_schedules = [s for s in ('constant', 'step', 'scaled')
                          if (layout, seed, alpha, s, updates) in index]
    require(schedules == expected_schedules, 'Missing or repeated policy schedules')
    for schedule in schedules:
        record = index[layout, seed, alpha, schedule, updates]
        panel = page.locator(f'#policies [data-schedule="{schedule}"]')
        for field in ('updates', 'shortest', 'successes', 'cutoff', 'traps'):
            require(int(panel.get_attribute('data-' + field)) == int(record[field]),
                    f'Wrong policy metric {layout}/{schedule}/{field}')
        cells = panel.locator('.cell').evaluate_all(
            '(cells) => cells.map(c => ({row:Number(c.dataset.row),col:Number(c.dataset.col),'
            'classes:c.className,text:c.textContent,disabled:c.disabled}))')
        height, width, trap = geometry(layout)
        require(len(cells) == height * width, 'Wrong grid dimensions')
        actions = policy(record)
        for cell in cells:
            point = cell['row'], cell['col']
            if point not in actions:
                require(cell['disabled'], 'Terminal cell is enabled')
                continue
            _, outcome = trace(record, point)
            require(ARROWS[actions[point] - 1] in cell['text'], 'Wrong rendered action')
            require(outcome in cell['classes'].split(), f'Wrong rendered outcome {layout}/{point}')
        chosen = {}
        for point in sorted(actions):
            outcome = trace(record, point)[1]
            chosen.setdefault('success' if outcome == 'success' else 'failure', point)
        for point in chosen.values():
            panel.locator(f'.cell[data-row="{point[0]}"][data-col="{point[1]}"]').click()
            # A selected start must be applied to every schedule.
            for other in schedules:
                target = page.locator(f'#policies [data-schedule="{other}"]')
                current = index[layout, seed, alpha, other, updates]
                path, outcome = trace(current, point)
                expected = ' → '.join(f'({r},{c})' for r, c in path)
                require(target.locator('.routebox > div').inner_text() == expected, 'Wrong displayed route')
                label = target.locator('.routebox > b').inner_text()
                prefix = {'success': '到达目标', 'trap': '进入陷阱', 'cutoff': '循环'}[outcome]
                require(label.startswith(prefix), f'Wrong route outcome {label}')
                marked = target.locator('.cell.route').evaluate_all(
                    '(cells) => cells.map(c => [Number(c.dataset.row),Number(c.dataset.col)])')
                require({tuple(c) for c in marked} == set(path), 'Wrong route highlights')
    return len(schedules)

def check_viewer(directory, html, chromium):
    index = rows_from(directory)
    errors, external = [], []
    combinations = policies_checked = 0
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
            defaults = page.locator('#basis,#budget,#alpha,#layout').evaluate_all(
                '(els) => Object.fromEntries(els.map(e => [e.id,e.value]))')
            require(defaults == dict(basis='updates', budget='1200', alpha='0.6', layout='8x9-gate'),
                    f'Wrong default controls {defaults}')
            require(page.locator('#seed').input_value() == '9616', 'Wrong default seed')
            seeds = page.locator('#seed option').evaluate_all('(els) => els.map(e => Number(e.value))')
            require(seeds == list(range(9616, 9628)), 'Wrong seed choices or reference-seed leakage')
            for basis in ('updates', 'draws'):
                page.locator('#basis').select_option(basis)
                for alpha in (0., .6):
                    page.locator('#alpha').select_option('0' if alpha == 0 else '0.6')
                    for budget in BUDGETS:
                        page.locator('#budget').select_option(str(budget))
                        check_overview(page, index, basis, alpha, budget)
                        combinations += 1
            # Exercise all layouts and applicable schedules at multiple checkpoints,
            # with representative seeds. All twelve seeds already enter aggregates.
            for layout in LAYOUTS:
                page.locator('#layout').select_option(layout)
                for basis in ('updates', 'draws'):
                    page.locator('#basis').select_option(basis)
                    for alpha in (0., .6):
                        page.locator('#alpha').select_option('0' if alpha == 0 else '0.6')
                        for budget in (600, 1200, 2400):
                            page.locator('#budget').select_option(str(budget))
                            for seed in (9616, 9621, 9627):
                                page.locator('#seed').select_option(str(seed))
                                policies_checked += check_policies(page, index, layout, seed, basis, alpha, budget)
            page.locator('#overview tr[data-layout="4x4-gate"] button').click()
            require(page.locator('#layout').input_value() == '4x4-gate', 'Overview navigation failed')
            for width in (320, 390, 820, 1366):
                page.set_viewport_size(dict(width=width, height=1100))
                require(page.evaluate('document.documentElement.scrollWidth <= innerWidth'),
                        f'Horizontal overflow at {width}')
                for selector in ('#basis', '#budget', '#alpha', '#layout', '#seed', '#policies'):
                    box = page.locator(selector).bounding_box()
                    require(box and box['x'] >= 0 and box['x'] + box['width'] <= width + 1,
                            f'{selector} outside {width}px viewport')
            require(not external, f'External requests {external}')
            require(not errors, f'Page errors {errors}')
        finally:
            browser.close()
    print(f'Checked {combinations} aggregate selections and {policies_checked} policies, '
          'four widths, no page errors or external requests')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('html', type=Path)
    parser.add_argument('--chromium')
    args = parser.parse_args()
    check_viewer(args.directory.resolve(), args.html.resolve(), args.chromium)
