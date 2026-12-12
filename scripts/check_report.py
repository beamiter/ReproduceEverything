#!/usr/bin/env python3
"""Read offline reports. Later selections replace earlier ones, even after failure."""

import argparse
import json
import pathlib
import re

if __package__:
    from . import check_all as runner
else:
    import check_all as runner


def load_report(directory):
    path = pathlib.Path(directory)
    if path.is_dir():
        path /= 'summary.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(report, dict) or report.get('schema') != 1:
        raise ValueError(f'{path} is not a version 1 offline report')
    selected, rows = report.get('selected'), report.get('results')
    if not isinstance(selected, list) or not all(
            isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-]+', name) for name in selected):
        raise ValueError(f'{path} has invalid suite names')
    if (not selected or len(set(selected)) != len(selected) or not isinstance(rows, list)
            or not isinstance(report.get('complete'), bool)
            or not isinstance(report.get('full_run'), bool)):
        raise ValueError(f'{path} has invalid suite metadata')
    by_name = {}
    for row in rows:
        name = row.get('suite') if isinstance(row, dict) else None
        if (name not in selected or name in by_name or not isinstance(row.get('status'), str)
                or (row['status'] == 'passed' and row.get('exit') != 0)):
            raise ValueError(f'{path} has an inconsistent result for {name!r}')
        by_name[name] = row
    if report['complete'] and len(by_name) != len(selected):
        raise ValueError(f'{path} is marked complete but lacks results')
    return path, report, by_name


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def input_status(record):
    if record is None:
        return 'unrecorded'
    if not isinstance(record, dict) or record.get('profile') != runner.INPUT_PROFILE:
        return 'invalid'
    files = record.get('files')
    if record.get('error') or record.get('final_sha256') is None:
        return 'unavailable'
    if (not isinstance(files, dict) or not files or not all(map(_is_digest, files.values()))
            or runner.input_id(files) != record.get('sha256')
            or not _is_digest(record['final_sha256'])):
        return 'invalid'
    changed = record.get('changed', [])
    if not isinstance(changed, list) or not all(isinstance(p, str) for p in changed):
        return 'invalid'
    if record['sha256'] != record['final_sha256']:
        return 'changed'
    return 'invalid' if changed else 'stable'


def verify(inputs, rows, current):
    # Ignore fully superseded reports just as we do for assertion totals.
    # Read only the local checkout and the archived suite logs. Manifest
    # paths from a report are data for comparison, never files to open.
    reference = runner.source_snapshot(runner.ROOT) if current else None
    baseline = reference.get('files') if current else None
    origins = []
    for source in sorted({r['source'] for r in rows}):
        record = inputs[source-1]
        status = input_status(record)
        info = dict(source=source, status=status)
        if status in ('stable', 'changed'):
            info['sha256'] = record['sha256']
            if baseline is None and not current:
                baseline = record['files']
            if baseline is not None:
                info['different_files'] = runner.changed_files(baseline, record['files'])
            if status == 'changed':
                info['changed_during_run'] = record.get('changed', [])
        origins.append(info)

    states = {origin['status'] for origin in origins}
    if current and baseline is None:
        states.add('unavailable')
    state = next((s for s in ('invalid', 'changed', 'unavailable', 'unrecorded')
                  if s in states), 'matched')
    if state == 'matched' and any(o.get('different_files') for o in origins):
        state = 'different' if current else 'mixed'
    logs = {}
    for row in rows:
        logs.setdefault(row['log_status'], []).append(row['suite'])
    return dict(verified=state == 'matched' and set(logs) == {'verified'},
                inputs=state, current=current, sources=origins, logs=logs)


def summarize(directories, *, current=False):
    newest, sources, inputs, incomplete = {}, [], [], set()
    for directory in directories:
        path, report, rows = load_report(directory)
        sources.append(str(path))
        inputs.append(report.get('inputs'))
        if not report['complete']:
            incomplete.add(len(sources))
        for name in report['selected']:
            # An interrupted retest must not inherit a previous success.
            row = rows.get(name, {})
            log = path.parent / (name + '.log')
            newest[name] = dict(suite=name, status=row.get('status', 'not_run'),
                                exit=row.get('exit'), source=len(sources),
                                log=str(log))
            if 'log_sha256' in row:
                newest[name]['log_sha256'] = row['log_sha256']
            if name == 'full_e2e' and row and 'e2e_settings' in report:
                settings = report['e2e_settings']
                if (not isinstance(settings, dict) or settings.get('optimization') not in ('default', '-O0')
                        or not isinstance(settings.get('isolated'), bool)):
                    raise ValueError(f'{path} has invalid E2E settings')
                newest[name]['e2e_settings'] = settings
    complete = all(row['source'] not in incomplete and
                   row['status'] not in ('not_run', 'running', 'interrupted')
                   for row in newest.values())
    passed = all(row['status'] == 'passed' for row in newest.values())
    merged = len(sources) > 1
    status = ('passed' if passed else 'failed') if complete else 'incomplete'
    combined = dict(sources=sources, merged=merged, complete=complete, status=status,
                    full_run=not merged and report['full_run'], selected=list(newest),
                    results=list(newest.values()))
    for row in combined['results']:
        row['log_status'] = runner.log_status(pathlib.Path(row['log']), row)
    combined['verification'] = verify(inputs, combined['results'], current)
    expected = {name for name, _ in runner.commands('julia')}
    combined['coverage'] = dict(complete=set(newest) == expected, missing=sorted(expected - set(newest)),
                                unexpected=sorted(set(newest) - expected))
    # Read the local copies next to summary.json. Its absolute log paths
    # may refer to an earlier directory, e.g. after archiving a run.
    runner.add_test_counts(combined)
    return combined


def print_table(report):
    inputs = {s['source']: s for s in report['verification']['sources']}
    for i, source in enumerate(report['sources'], 1):
        suffix = inputs.get(i, {}).get('sha256', '')[:12]
        print(f'[{i}] {source}' + (f'  {suffix}' if suffix else ''))
    print(f'{"suite":<24} {"status":<14} {"passed":>8}  source')
    for row in report['results']:
        passed = row.get('test_counts', {}).get('passed', '-')
        print(f'{row["suite"]:<24} {row["status"]:<14} {passed:>8}  [{row["source"]}]')
    for row in report['results']:
        if 'e2e_settings' in row:
            settings = row['e2e_settings']
            mode = 'isolated' if settings['isolated'] else 'shared'
            print(f'E2E optimization={settings["optimization"]} runtime={mode}')
    scope = 'merged selections' if report['merged'] else (
        'full run' if report['full_run'] else 'subset')
    evidence = report['verification']
    target = 'checkout' if evidence['current'] else 'reports'
    print(f'Inputs ({target}) {evidence["inputs"]}, logs ' +
          ', '.join(f'{k}={len(v)}' for k, v in sorted(evidence['logs'].items())))
    for source in evidence['sources']:
        for key in ('different_files', 'changed_during_run'):
            if source.get(key):
                files = source[key]
                print(f'[{source["source"]}] {key} ({len(files)}) ' + ', '.join(files[:10]))
    for state in ('changed', 'missing', 'invalid'):
        if state in evidence['logs']:
            print('Logs ' + state + ' ' + ', '.join(evidence['logs'][state]))
    counts = report['test_counts']
    print(f'{scope}, {report["status"]}, {len(report["results"])} suites')
    print(f'passed={counts["passed"]} broken={counts["broken"]} skipped={counts["skipped"]} '
          f'expected_failures={counts["expected_failures"]}')
    if counts['unavailable']:
        print('Count unavailable for ' + ', '.join(counts['unavailable']))
    if counts['other']:
        print('Outside assertion totals ' + ', '.join(counts['other']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+', help='output directories or summary.json files, oldest first')
    parser.add_argument('--json', action='store_true', help='write the combined report to stdout')
    parser.add_argument('--verify', action='store_true',
                        help='require matching stable inputs and verified logs for all retained suites')
    parser.add_argument('--current', action='store_true',
                        help='also require matching inputs in this checkout (implies --verify)')
    parser.add_argument('--require-all', action='store_true',
                        help='require the exact current suite list, including across merged reports')
    args = parser.parse_args(argv)
    try:
        report = summarize(args.reports, current=args.current)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print_table(report)
        if (args.verify or args.current) and not report['verification']['verified']:
            print('Verification failed. Check input and log statuses above.')
        if args.require_all and not report['coverage']['complete']:
            for kind in ('missing', 'unexpected'):
                if report['coverage'][kind]:
                    print('Suites ' + kind + ' ' + ', '.join(report['coverage'][kind]))
    verification = report['verification']
    damaged = (set(verification['logs']) & {'missing', 'invalid', 'changed'} or
               verification['inputs'] == 'invalid')
    return int(report['status'] != 'passed' or bool(report['test_counts']['unavailable'])
               or bool(damaged) or ((args.verify or args.current) and not verification['verified'])
               or (args.require_all and not report['coverage']['complete']))


if __name__ == '__main__':
    raise SystemExit(main())
