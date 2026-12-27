"""Optional offline UI test: python3 scripts/tests/test_check_report_viewer.py."""

import json
from pathlib import Path


def check_viewer():
    from playwright.sync_api import expect, sync_playwright
    from test_check_report import ReportTests

    fixture = ReportTests()
    fixture.setUp()
    try:
        old = fixture.timed('old', {'core': 8, 'inventory': 1, 'drive_lab': 3}, jobs=2)
        new = fixture.timed('new', {'core': 6, 'inventory': 4, 'drive_lab': 9})
        (old / 'drive_lab.log').unlink()
        data = fixture.read('--baseline', old, new)
        path = old / 'summary.json'
        raw = json.loads(path.read_text())
        raw['results'][0].update(status='failed', exit=1)
        path.write_text(json.dumps(raw))
        attempts = fixture.read('--attempts', '--verify', old, new)
        plain = fixture.read(new)
        legacy = fixture.read(new)
        legacy.pop('timing')
        for row in legacy['results']:
            for key in ('seconds', 'jobs', 'python_version'):
                row.pop(key)
        viewer = Path(__file__).resolve().parents[2] / 'docs/regression_viewer.html'
        with sync_playwright() as p:
            browser = p.firefox.launch(headless=True)
            page = browser.new_page(offline=True, accept_downloads=True)
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(viewer.as_uri())

            def load(report, name, selector='#file'):
                page.locator(selector).set_input_files(dict(
                    name=name, mimeType='application/json', buffer=json.dumps(report).encode()))

            names = page.locator('#list button.row > .mono')
            load(data, 'combined.json')
            expect(page.locator('#elapsedNote')).to_contain_text('2 个套件')
            page.locator('#sort').select_option('slowest')
            expect(names.first).to_have_text('drive_lab')
            page.locator('#sort').select_option('delta')
            expect(names.first).to_have_text('inventory')
            expect(page.locator('#list .elapsed').first).to_contain_text('+3.00 s *')
            page.locator('#list button.row').first.click()
            expect(page.locator('.detail').first).to_contain_text('并发上限 不同或缺失')
            page.locator('#slowest button').first.click()
            expect(page.locator('#query')).to_have_value('drive_lab')
            expect(page.locator('.detail').first).to_contain_text('不计算耗时差')
            for width in (320, 390, 741, 1366):
                page.set_viewport_size({'width': width, 'height': 960})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            with page.expect_download() as download:
                page.locator('#save').click()
            copy = fixture.root / 'report.html'
            download.value.save_as(copy)
            page.goto(copy.as_uri())
            expect(page.locator('#elapsedNote')).to_contain_text('2 个套件')
            page.locator('#clear').click()
            expect(page.locator('#difference')).to_be_hidden()
            load(attempts, 'attempts.json')
            expect(page.locator('#attemptTitle')).to_contain_text('同输入恢复 1 个')
            page.locator('#attemptTitle').click()
            expect(page.locator('#attemptStats')).to_contain_text('2 次复跑累计 10.00 s')
            expect(page.locator('#attemptStats')).to_contain_text('1 次，累计 4.00 s')
            expect(page.locator('#attemptNote')).to_contain_text('1 条记录未计入')
            page.locator('#attemptList button').first.click()
            expect(page.locator('.detail').first).to_contain_text('[1] 失败 · 8.00 s')
            expect(page.locator('.detail').first).to_contain_text('[2] 通过 · 6.00 s')
            page.set_viewport_size({'width':320, 'height':960})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            with page.expect_download() as download:
                page.locator('#save').click()
            saved = fixture.root / 'attempts.html'
            download.value.save_as(saved)
            page.goto(saved.as_uri())
            expect(page.locator('#attemptTitle')).to_contain_text('同输入恢复 1 个')
            attempts['attempts']['suites']['core']['outcome'] = 'passed_again'
            load(attempts, 'contradictory.json')
            expect(page.locator('#error')).to_be_visible()
            expect(page.locator('#attemptTitle')).to_contain_text('同输入恢复 1 个')
            load(legacy, 'legacy.json')
            expect(page.locator('#origin')).to_have_text('legacy.json')
            expect(page.locator('#attempts')).to_be_hidden()
            expect(page.locator('#timing')).to_be_hidden()
            expect(page.locator('#sort')).to_be_hidden()
            load(plain, 'plain.json')
            expect(page.locator('#origin')).to_have_text('plain.json')
            load(legacy, 'legacy.json', '#second')
            expect(page.locator('#elapsedNote')).to_contain_text('0 个套件')
            plain['results'][0]['seconds'] = True
            load(plain, 'invalid.json')
            expect(page.locator('#error')).to_be_visible()
            expect(page.locator('#origin')).to_have_text('plain.json')
            assert not errors, errors
            browser.close()
    finally:
        fixture.doCleanups()


if __name__ == '__main__':
    check_viewer()
    print('Offline timing viewer checks passed.')
