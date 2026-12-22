"""Optional headless Chromium checks of the offline transfer-policy viewer."""
import argparse
import csv
import gzip
from pathlib import Path
import re

from playwright.sync_api import sync_playwright

LAYOUTS = ('4x4-center', '4x4-gate', '5x6-center', '5x6-gate', '8x9-center', '8x9-gate')
METHODS = ('latest', 'frozen', 'residual', 'ascent', 'graph')
PICKS = dict(frozen='frozen', residual='residual_pick', ascent='ascent_pick', graph='graph_pick')
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ARROWS = ('↑', '↓', '←', '→')


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def geometry(layout):
    size, kind = layout.split('-')
    h, w = map(int, size.split('x'))
    trap = ((h+1)//2, (w+1)//2) if kind == 'center' else (h-1, w)
    cells = [(r, c) for c in range(1, w+1) for r in range(1, h+1)
             if (r, c) not in (trap, (h, w))]
    return h, w, trap, cells


def load(directory):
    with gzip.open(directory/'records.csv.gz', 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    rows = [r for r in rows if int(r['seed']) not in (9679,9692)]
    require({int(r['seed']) for r in rows} == set(range(9700, 9712)), 'Wrong confirmation seed cohort')
    index = {(r['layout'], int(r['seed']), float(r['alpha']), r['schedule'], int(r['updates'])): r
             for r in rows}
    require(len(index) == len(rows), 'Duplicate CSV keys')
    return index


def selected(index, layout, seed, alpha, schedule, base, method):
    factor = len(geometry(layout)[3])//14
    row = index[layout, seed, alpha, schedule, base*factor]
    update = int(row['updates'] if method == 'latest' else row[PICKS[method]])
    require(update <= int(row['updates']), 'Selected future policy')
    return index[layout, seed, alpha, schedule, update]


def trace(row, start):
    h, w, trap, cells = geometry(row['layout'])
    require(len(row['actions']) == len(cells), 'Wrong action coverage')
    policy = dict(zip(cells, map(int, row['actions'])))
    path, seen = [start], {start}
    for _ in range(h*w):
        dr, dc = DIRECTIONS[policy[path[-1]]-1]
        cell = max(1, min(h, path[-1][0]+dr)), max(1, min(w, path[-1][1]+dc))
        path.append(cell)
        if cell == (h, w):
            return path, 'success'
        if cell == trap:
            return path, 'trap'
        if cell in seen:
            return path, 'cutoff'
        seen.add(cell)
    return path, 'cutoff'


def overview(page, index, alpha, schedule):
    rows = page.locator('#overview tr[data-layout]').evaluate_all(
        '(rows)=>rows.map(r=>({layout:r.dataset.layout,data:{...r.dataset},'
        'shown:[...r.querySelectorAll("td:not(:first-child) .sub")].map(e=>e.textContent)}))')
    require({r['layout'] for r in rows} == set(LAYOUTS), 'Missing overview maps')
    for row in rows:
        layout = row['layout']
        n = len(geometry(layout)[3])
        require(int(row['data']['totalChecks']) == 156, 'Wrong overview denominator')
        visible = []
        for method in METHODS:
            perfect = sum(int(selected(index, layout, seed, alpha, schedule, base, method)['shortest']) == n
                          for seed in range(9700, 9712) for base in range(1200, 2401, 100))
            require(int(row['data']['perfect'+method.capitalize()]) == perfect,
                    f'Wrong perfect count {layout}/{method}/{alpha}/{schedule}')
            visible.append(f'{perfect} / 156')
        require(row['shown'] == visible, 'Wrong visible aggregate fractions')


def policies(page, index, layout, seed, alpha, schedule, base, left, right, routes):
    snapshot = page.locator('#policies .policy[data-side]').evaluate_all(
        '(panels)=>panels.map(p=>({data:{...p.dataset},stats:[...p.querySelectorAll(".stats b")].map(b=>b.textContent),cells:[...p.querySelectorAll(".cell")].map(c=>'
        '({row:Number(c.dataset.row),col:Number(c.dataset.col),arrow:c.querySelector("strong").textContent,'
        'classes:c.className,disabled:c.disabled}))}))')
    require([p['data']['side'] for p in snapshot] == ['left', 'right'], 'Wrong comparison panels')
    selections = {}
    for panel, method in zip(snapshot, (left, right)):
        data = panel['data']
        row = selected(index, layout, seed, alpha, schedule, base, method)
        selections[data['side']] = row
        require(data['method'] == method and int(data['selectedUpdates']) == int(row['updates']),
                'Wrong selected checkpoint')
        for field in ('shortest', 'successes', 'cutoff'):
            require(int(data[field]) == int(row[field]), 'Wrong policy result')
        h, w, _, cells = geometry(layout)
        require(panel['stats'] == [f"{row['shortest']}/{len(cells)}",
                                   f"{row['successes']}/{len(cells)}", row['cutoff']],
                'Wrong visible selected policy metrics')
        actions = dict(zip(cells, map(int, row['actions'])))
        require(len(panel['cells']) == h*w, 'Wrong grid dimensions')
        starts = {}
        for cell in panel['cells']:
            start = cell['row'], cell['col']
            if start not in actions:
                require(cell['disabled'], 'Terminal is actionable')
                continue
            _, outcome = trace(row, start)
            require(cell['arrow'] == ARROWS[actions[start]-1] and outcome in cell['classes'].split(),
                    'Wrong action or displayed cell outcome')
            starts.setdefault('success' if outcome == 'success' else 'failure', start)
        if routes:
            for start in starts.values():
                page.locator(f'#policies [data-side="{data["side"]}"] '
                             f'.cell[data-row="{start[0]}"][data-col="{start[1]}"]').click()
                for side, record in selections.items():
                    target = page.locator(f'#policies [data-side="{side}"]')
                    path, outcome = trace(record, start)
                    require(target.locator('.routebox > div').inner_text()
                            == ' → '.join(f'({r},{c})' for r, c in path), 'Wrong displayed route')
                    label = target.locator('.routebox > b').inner_text()
                    require(label.startswith({'success':'到达目标','trap':'进入陷阱','cutoff':'循环'}[outcome]),
                            'Wrong route outcome')


def check(directory, html, chromium):
    index = load(directory)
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
            expected = dict(layout='8x9-gate', seed='9700', alpha='0.6', schedule='step',
                            updates='1200', leftMethod='latest', rightMethod='graph')
            for control, value in expected.items():
                require(page.locator('#'+control).input_value() == value, f'Wrong default {control}')
            require(page.locator('#seed option').evaluate_all('(els)=>els.map(e=>Number(e.value))')
                    == list(range(9700, 9712)), 'Wrong seed controls')
            for alpha in (0., .6):
                page.locator('#alpha').select_option('0' if alpha == 0 else '0.6')
                for schedule in ('constant', 'step'):
                    page.locator('#schedule').select_option(schedule)
                    overview(page, index, alpha, schedule)
            for layout in LAYOUTS:
                page.locator('#layout').select_option(layout)
                for seed in (9700, 9711):
                    page.locator('#seed').select_option(str(seed))
                    for alpha, schedule in ((0., 'constant'), (.6, 'step')):
                        page.locator('#alpha').select_option('0' if alpha == 0 else '0.6')
                        page.locator('#schedule').select_option(schedule)
                        for base in (600, 1200, 2400):
                            page.locator('#updates').fill(str(base))
                            page.locator('#updates').dispatch_event('input')
                            for right in METHODS:
                                left = 'latest' if right != 'latest' else 'graph'
                                page.locator('#leftMethod').select_option(left)
                                page.locator('#rightMethod').select_option(right)
                                policies(page, index, layout, seed, alpha, schedule, base, left, right,
                                         routes=base == 1200 and seed == 9700)
                                checked += 1
            for button, seed, layout, base in [('rescue',9701,'8x9-center',1500),
                                                 ('detour',9708,'8x9-center',1200),
                                                 ('fallback',9706,'8x9-gate',1500)]:
                page.locator('#'+button).click()
                policies(page,index,layout,seed,.6,'constant',base,'latest','graph',routes=True)
            page.locator('#updates').fill('600')
            page.locator('#updates').dispatch_event('input')
            require(page.locator('#previous').is_disabled(), 'Previous boundary failed')
            page.locator('#next').click()
            require(page.locator('#updates').input_value() == '700', 'Next button failed')
            page.locator('#updates').fill('2400')
            page.locator('#updates').dispatch_event('input')
            require(page.locator('#next').is_disabled(), 'Next boundary failed')
            page.locator('#overview tr[data-layout="4x4-gate"] button').click()
            require(page.locator('#layout').input_value() == '4x4-gate', 'Overview navigation failed')
            for width in (320, 390, 820, 1366):
                page.set_viewport_size(dict(width=width, height=1100))
                require(page.evaluate('document.documentElement.scrollWidth <= innerWidth'),
                        f'Horizontal overflow at {width}px')
                for control in ('layout', 'seed', 'alpha', 'schedule', 'updates', 'leftMethod', 'rightMethod'):
                    box = page.locator('#'+control).bounding_box()
                    require(box and box['x'] >= 0 and box['x']+box['width'] <= width+1,
                            f'{control} outside viewport')
            require(not external, f'External requests {external}')
            require(not errors, f'Page errors {errors}')
        finally:
            browser.close()
    print(f'Checked all cross-map aggregates, {checked} policy comparisons, routes and four widths; '
          'no external requests or page errors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('html', type=Path)
    parser.add_argument('--chromium')
    args = parser.parse_args()
    check(args.directory.resolve(), args.html.resolve(), args.chromium)
