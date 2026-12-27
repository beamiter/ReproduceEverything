"""Optional offline Chromium checks for the route-budget comparison and CSV download."""
import argparse
import csv
import itertools
from pathlib import Path

from playwright.sync_api import sync_playwright

from check_gridworld_scale import LAYOUTS, oracle, setup
from check_gridworld_stability import require
from check_transfer_viewer import trace
from gridworld_budget import analyze, paired_budgets

METHODS = ('latest', 'graph', 'bounded_0', 'bounded_2', 'bounded_4')
CSV_HEADER = ('layout seed alpha schedule updates side method picked fallback step '
              'row col action distance state').split()


def key(row):
    return row['layout'], row['seed'], row['alpha'], row['schedule']


def download(page, current, expected):
    with page.expect_download(timeout=8000) as info:
        page.locator('#download').click()
    file = info.value
    name = "gridworld-{layout}-{seed}-{updates}.csv".format(**current)
    require(file.suggested_filename == name and not file.failure(), 'Route download failed')
    with file.path().open(newline='', encoding='utf-8') as stream:
        require(list(csv.reader(stream)) == [CSV_HEADER, *expected], 'Wrong exported route')


def check_pair(page, index, current, methods, start, save=False):
    layout = current['layout']
    h, w, trap, cells, _ = setup(layout)
    dist, _ = oracle(layout)
    panels = page.locator('.panel').evaluate_all("""panels => panels.map(p => ({
        method:p.querySelector('select').value,
        picked:p.querySelector('.status b').textContent,
        fallback:!!p.querySelector('.warning'),
        stats:[...p.querySelectorAll('.stats b')].map(el=>el.textContent),
        label:p.querySelector('.metric b').textContent,
        steps:Number(p.querySelector('.metric strong').textContent),
        actual:p.querySelector('.actual').textContent,
        reference:[...p.querySelector('.reference').points].map(pt=>[Math.ceil(pt.y),Math.ceil(pt.x)]),
        path:[...p.querySelector('.route').points].map(pt=>[Math.ceil(pt.y),Math.ceil(pt.x)]),
        cells:[...p.querySelectorAll('.cell')].map(el=>[el.disabled,el.getAttribute('aria-pressed'),
                                                    el.querySelector('span')?.textContent])
    }))""")
    require(len(panels) == 2, 'Expected two policies')
    records = []
    for side, panel, method in zip(('left', 'right'), panels, methods):
        update, fallback = current['picks'][method], current['fallback'][method]
        row = index[key(current), update]
        require(panel['method'] == method and panel['picked'] == f'{update:,}' and
                panel['fallback'] == fallback, 'Wrong selection or fallback')
        extra = row['max_extra_steps']
        require(panel['stats'] == [f"{row['shortest']}/{len(cells)}", f"{row['successes']}/{len(cells)}",
                                   '—' if extra is None else str(extra)], 'Wrong route totals')
        path, status = trace(row, start)
        outcome = {'success':'goal', 'trap':'trap', 'cutoff':'cycle'}[status]
        label = {'success':'最短路', 'trap':'落入陷阱', 'cutoff':'循环'}[status]
        delay = len(path) - 1 - dist[start]
        if outcome == 'goal' and delay:
            label = f'多走 {delay} 步'
        require(panel['label'] == label and panel['steps'] == len(path)-1, 'Wrong route outcome')
        require(list(map(tuple, panel['path'])) == path and
                panel['actual'].endswith(' → '.join(f'({r},{c})' for r,c in path)), 'Wrong policy route')
        best = list(map(tuple, panel['reference']))
        require(best[0] == start and best[-1] == (h, w) and len(best) == dist[start]+1 and
                all(cell in dist for cell in best) and
                all(abs(a-c)+abs(b-d) == 1 for (a,b),(c,d) in zip(best,best[1:])), 'Wrong shortest route')
        require(len(panel['cells']) == h*w, 'Wrong map size')
        for j, (disabled, pressed, mark) in enumerate(panel['cells']):
            cell = (j//w + 1, j%w + 1)
            require(disabled == (cell in (trap, (h,w))), 'Wrong terminal cell')
            if not disabled:
                walk, end = trace(row, cell)
                delta = len(walk) - 1 - dist[cell]
                symbol = {'trap':'×', 'cutoff':'↻', 'success':f'+{delta}' if delta else ''}[end]
                require(pressed == str(cell == start).lower() and mark == symbol, 'Wrong heatmap')
        if save:
            actions = dict(zip(cells, row['actions']))
            for j, cell in enumerate(path):
                last = j == len(path)-1
                state = outcome if last else 'move' if j else 'start'
                fields = [*key(row), current['updates'], side, method, update, int(fallback), j, *cell,
                          '' if last else actions[cell], dist.get(cell, ''), state]
                records.append(list(map(str, fields)))
    if save:
        download(page, current, records)


def check_examples(page, rows, index):
    samples = [row for row in rows if row['evaluation']]
    cases = {
        'change': [r for r in samples if not r['fallback']['bounded_0'] and
                   r['picks']['graph'] != r['picks']['bounded_0']],
        'strict': [r for r in samples if r['fallback']['bounded_0'] and not r['fallback']['graph']],
        'fallback': [r for r in samples if r['fallback']['graph']],
    }
    checked = 0
    for name, group in cases.items():
        button = page.locator('#'+name)
        require(button.is_disabled() == (not group), 'Wrong empty case state')
        for j, row in enumerate(group):
            if checked:
                button.click()
            require(button.inner_text().endswith(f'{j+1}/{len(group)}'), 'Wrong case counter')
            pick = index[key(row), row['picks']['graph']]
            start = pick['worst_row'], pick['worst_col']
            check_pair(page, index, row, ('graph','bounded_0'), start, save=j == 0)
            checked += 1
    return checked


def check_paired(page, rows, index):
    # Verify keyboard navigation and drill-down even when retraining changed the routes.
    cell = page.locator('#heat button[aria-pressed=true]')
    cell.press('ArrowUp')
    require(page.locator('#caseName').inner_text().endswith('1100'), 'Previous budget')
    cell.press('ArrowDown')
    require(page.locator('#caseName').inner_text().endswith('1200'), 'Next budget')
    page.locator('#mapCases button').last.click()
    current = index[('8x9-gate', 9702, '0.6', 'step'), 6000]
    check_pair(page, index, current, ('latest', 'graph'), (current['worst_row'], current['worst_col']))
    groups = paired_budgets(rows)
    for config, series in itertools.groupby(groups, lambda g: (
            g['alpha'], g['schedule'], g['method'], g['criterion'])):
        alpha, schedule, method, criterion = config
        series = list(series)
        goal = 9 if method == 'graph' else 12
        page.evaluate("""([alpha,schedule,method,criterion,goal]) => {
            for (const [id, value] of Object.entries({replay:alpha,rate:schedule,rule:method,criterion,threshold:goal}))
                document.getElementById(id).value = value;
            document.getElementById('threshold').dispatchEvent(new Event('change'));
        }""", [*config, goal])
        expected = [next((str(g['base_updates']) for g in series if g[f] >= goal), '未达标')
                    for f in ('joint', 'retained')]
        require(page.locator('#milestones b').all_text_contents() == expected, 'Incorrect threshold')
        table = page.locator('#heat tr').evaluate_all(
            '(rows)=>rows.map(tr=>[...tr.cells].map(td=>Number(td.textContent)))')
        for group, line in zip(series, table, strict=True):
            base = group['base_updates']
            counts = []
            for seed in range(9700, 9712):
                passed = 0
                for layout in LAYOUTS:
                    trial = layout, seed, alpha, schedule
                    row = index[trial, base * setup(layout)[-1]]
                    picked = index[trial, row['picks'][method]]
                    passed += picked[criterion] == len(picked['actions'])
                counts.append(passed)
            require(line == [base, group['joint'], group['retained'], *counts], 'Wrong seed outcomes')
        with page.expect_download() as download:
            page.locator('#savePaired').click()
        with download.value.path().open(newline='', encoding='utf-8') as stream:
            require(list(csv.DictReader(stream)) == [{k: str(v) for k, v in g.items()} for g in series],
                    f'Wrong paired CSV at {config}')
    return len(groups)


def check(directory, html, chromium):
    rows, cohorts = analyze(directory)
    index = {(key(r),r['updates']):r for r in rows}
    errors, external = [], []
    checked = 0
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=chromium)
        page = browser.new_page(offline=True, accept_downloads=True)
        page.on('pageerror', lambda err: errors.append(str(err)))
        page.on('request', lambda req: external.append(req.url) if req.url.startswith(('http:', 'https:')) else None)
        try:
            # Exercise the exported document verbatim without requiring file:// navigation.
            page.set_content(html.read_text(encoding='utf-8'))
            cases = check_examples(page, rows, index)
            for layout, alpha, schedule in itertools.product(LAYOUTS, ('0.0','0.6'), ('constant','step')):
                for control, value in [('layout',layout), ('alpha',alpha), ('schedule',schedule)]:
                    page.locator('#'+control).select_option(value)
                totals = [c for c in cohorts if (c['layout'],c['alpha'],c['schedule']) == (layout,alpha,schedule)]
                table = page.locator('#cohorts tr').evaluate_all(
                    '(rows)=>rows.map(tr=>[...tr.cells].slice(1).map(td=>td.textContent))')
                expected = [[f"{r['perfect']}/156", f"{r['all_reached']}/156", str(r['fallback']),
                             str(r['used_older'])] for r in totals]
                require(table == expected, 'Incorrect evaluation totals')
                _, w, _, cells, factor = setup(layout)
                for j, method in enumerate(METHODS):
                    other = METHODS[(j+1) % len(METHODS)]
                    seed = 9700 if j%2 else 9711
                    base = (600, 1200, 1400, 1900, 2400)[j]
                    page.locator('#seed').select_option(str(seed))
                    page.locator('#left select').select_option(method)
                    page.locator('#right select').select_option(other)
                    page.locator('#updates').fill(str((base-600)//100))
                    start = cells[-1] if j%2 else cells[0]
                    page.locator('#start').select_option(str((start[0]-1)*w+start[1]-1))
                    current = index[(layout,seed,alpha,schedule),base*factor]
                    check_pair(page, index, current, (method,other), start, save=checked == 0)
                    checked += 1
            require(page.locator('#next').is_disabled(), 'Timeline upper bound')
            page.locator('#previous').click()
            require(page.locator('#updates').input_value() == '17', 'Previous checkpoint')
            page.locator('#updates').fill('0')
            require(page.locator('#previous').is_disabled(), 'Timeline lower bound')
            page.locator('#next').click()
            page.locator('#right .cell').nth(1).click()
            check_pair(page,index,index[(layout,seed,alpha,schedule),700*factor],(method,other),(1,2),save=True)
            page.locator('#showReference').uncheck()
            require(page.locator('#left .reference').is_hidden(), 'Shortest route toggle')
            paired = check_paired(page, rows, index)
            for width in (320, 390, 820, 1366):
                page.set_viewport_size(dict(width=width, height=1050))
                require(page.evaluate('document.documentElement.scrollWidth <= innerWidth'),
                        f'Horizontal overflow at {width}px')
            require(not external and not errors, f'External requests {external} or errors {errors}')
        finally:
            browser.close()
    print(f'Checked {len(cohorts)} aggregates, {checked} settings, {cases} examples, '
          f'{paired} paired budgets, downloaded routes and four widths offline')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('html', type=Path)
    parser.add_argument('--chromium')
    args = parser.parse_args()
    check(args.directory, args.html, args.chromium)
