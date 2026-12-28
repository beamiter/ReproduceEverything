#!/usr/bin/env python3
"""Read offline reports. Later selections replace earlier ones, even after failure."""

import argparse
import json
import os
import pathlib
import re
import shlex
import statistics
import sys
from fractions import Fraction

if __package__:
    from . import check_all as runner
else:
    import check_all as runner

# Keep the original report reader entry points available to callers.
load_report = runner.load_report
input_status = runner.input_status


def verify(inputs, rows, current, *, require_snapshot=False):
    # Ignore fully superseded reports just as we do for assertion totals.
    # Read only the local checkout and the archived suite logs. Manifest
    # paths from a report are data for comparison, never files to open.
    reference = runner.source_snapshot(runner.ROOT) if current else None
    baseline = reference.get('files') if current else None
    if require_snapshot and baseline is None:
        raise ValueError('cannot plan retries without a current checkout fingerprint')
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


def add_duration(result, row, report):
    # Timing is optional diagnostic data. Never count the placeholder zero
    # from a running process, or mistake a launch failure for a fast suite.
    seconds = row.get('seconds')
    if (result['status'] not in ('passed', 'failed', 'timeout', 'interrupted', 'error', 'log_error')
            or type(seconds) not in (int, float) or not 0 < seconds <= sys.float_info.max):
        return
    result['seconds'] = seconds
    jobs = report.get('jobs', 1)  # The serial runner omits this field.
    if type(jobs) is int and 0 < jobs < 2**53:
        result['jobs'] = jobs
    version = report.get('python_version')
    if isinstance(version, str) and re.fullmatch(r'[0-9]+[.][0-9]+[.][0-9]+', version):
        result['python_version'] = version


def timing_delta(row, ref, source, prior, unavailable):
    """Compare only two successful, individually verified measurements."""
    if ref is None:
        return dict(reason='no baseline')
    if row['status'] != 'passed' or ref['status'] != 'passed':
        return dict(reason='not passed')
    if 'seconds' not in row or 'seconds' not in ref:
        return dict(reason='missing time')
    if (row['log_status'] != 'verified' or ref['log_status'] != 'verified'
            or source['status'] != 'stable' or prior['status'] != 'stable'):
        return dict(reason='unverified evidence')
    if row['suite'] in unavailable:
        return dict(reason='missing counts')

    notes = []
    if source['sha256'] != prior['sha256']:
        notes.append('inputs')
    if row.get('test_counts') != ref.get('test_counts'):
        notes.append('counts')
    fields = ['jobs', 'python_version']
    if row['suite'] == 'full_e2e':
        fields.append('e2e_settings')
    for field in fields:
        if field not in row or field not in ref or row[field] != ref[field]:
            notes.append(field)
    return dict(delta_seconds=row['seconds'] - ref['seconds'], notes=notes)


def compare_times(report, baseline):
    # Use each retained row's own source, even after merging several shards
    # and retries. A different input digest between runs is useful context.
    def sources(data):
        return {s['source']: s for s in data['verification']['sources']}
    current, previous = sources(report), sources(baseline)
    refs = {row['suite']: row for row in baseline['results']}
    unavailable = set(report['test_counts']['unavailable'] + baseline['test_counts']['unavailable'])
    pairs = {}
    for row in report['results']:
        name = row['suite']
        ref = refs.get(name)
        pairs[name] = timing_delta(row, ref, current[row['source']],
                                   previous[ref['source']] if ref else None, unavailable)
    report['timing']['comparison'] = dict(baseline=baseline, suites=pairs)


def attempt_outcome(events):
    """Describe the retained result, without diagnosing the cause of a failure."""
    last = events[-1]
    if last['kind'] != 'repeat':
        return 'insufficient'
    earlier = [e for e in events[:-1] if e['kind'] in ('first', 'repeat')]
    same = {e['status'] for e in earlier if e['input_sha256'] == last['input_sha256']}
    failures = {'failed', 'timeout'}
    if last['status'] == 'passed':
        if same & failures:
            return 'recovered'
        if any(e['status'] in failures for e in earlier):
            return 'passed_after_change'
        if 'passed' in same:
            return 'passed_again'
    elif last['status'] in failures and 'passed' in same:
        return 'new_failure'
    return 'other'


def attempt_history(histories, inputs):
    """Audit superseded selections separately from verification and assertion totals."""
    states = [input_status(record) for record in inputs]
    suites = {}
    for name, rows in histories.items():
        if len(rows) < 2:
            continue
        seen, events = {}, []
        previous = None
        for row in rows:
            index = row['source'] - 1
            log = row.get('log_status') or runner.log_status(pathlib.Path(row['log']), row)
            event = {k: row[k] for k in ('source', 'status', 'seconds', 'jobs') if k in row}
            event.update(input_status=states[index], log_status=log)
            events.append(event)
            if states[index] == 'stable':
                event['input_sha256'] = inputs[index]['sha256']
            if log == 'verified':
                event['log_sha256'] = row['log_sha256']
            if row['status'] in ('not_run', 'running', 'start_error'):
                event['kind'] = 'pending'
            elif states[index] != 'stable' or log != 'verified':
                event['kind'] = 'unverified'
            elif 'seconds' not in event:
                event['kind'] = 'untimed'
            else:
                # Use the same measurement identity as --sample-from, even
                # when the caller supplies copies from different directories.
                key = (event['input_sha256'], event['log_sha256'], event['seconds'])
                if key in seen:
                    event.update(kind='duplicate', duplicate_of=seen[key])
                else:
                    event['kind'] = 'repeat' if seen else 'first'
                    if previous:
                        event['after_pass'] = (previous['status'] == 'passed' and
                                               previous['input_sha256'] == event['input_sha256'])
                    previous = event
                    seen[key] = row['source']
        suites[name] = dict(events=events, outcome=attempt_outcome(events))

    repeats = [e for s in suites.values() for e in s['events'] if e['kind'] == 'repeat']
    def total(entries):
        try:
            return float(sum(Fraction(e['seconds']) for e in entries))
        except OverflowError:
            return None
    after_pass = [e for e in repeats if e['after_pass']]
    return dict(suites=suites, repeat_count=len(repeats), repeat_seconds=total(repeats),
                after_pass_count=len(after_pass), after_pass_seconds=total(after_pass))


def summarize(directories, *, current=False, refresh=False, sample=False, holdout=False, attempts=False,
              plan_retry=False):
    newest, sources, inputs, incomplete = {}, [], [], set()
    histories = {}
    resumable = set()
    shards = []
    for directory in directories:
        path, report, rows = load_report(directory)
        if refresh or sample or holdout:
            if not report['complete'] or report.get('status', 'passed') != 'passed':
                flag = '--holdout' if holdout else '--refresh-from' if refresh else '--sample-from'
                raise ValueError(f'{flag} needs a completed passing report: {path}')
        if refresh:
            # A refresh is one batch, not an ordered retry chain. Do not
            # let a duplicate selection hide failed or out-of-date evidence.
            overlap = sorted(set(newest).intersection(report['selected']))
            if overlap:
                raise ValueError('duplicate --refresh-from suites: ' + ', '.join(overlap))
            if 'shard' in report and shards and dict(report['shard'], index=1) != dict(shards[0], index=1):
                raise ValueError('--refresh-from shards disagree on the assignment plan')
        sources.append(str(path))
        inputs.append(report.get('inputs'))
        if 'shard' in report:
            shards.append(report['shard'])
        if not report['complete']:
            incomplete.add(len(sources))
            if runner.interrupted_with_pending(report, rows):
                resumable.add(len(sources))
        for name in report['selected']:
            # An interrupted retest must not inherit a previous success.
            row = rows.get(name, {})
            newest[name] = runner.archived_result(path, name, row)
            newest[name]['source'] = len(sources)
            add_duration(newest[name], row, report)
            if attempts:
                histories.setdefault(name, []).append(newest[name])
            if name == 'full_e2e' and row and 'e2e_settings' in report:
                settings = report['e2e_settings']
                if (not isinstance(settings, dict) or settings.get('optimization') not in ('default', '-O0')
                        or not isinstance(settings.get('isolated'), bool)):
                    raise ValueError(f'{path} has invalid E2E settings')
                newest[name]['e2e_settings'] = settings
    for row in newest.values():
        row['log_status'] = runner.log_status(pathlib.Path(row['log']), row)
    evidence = verify(inputs, newest.values(), current, require_snapshot=plan_retry)
    # An orderly interruption may contribute verified successes only when
    # every other selection from that run has been superseded.
    complete = all(
        (row['source'] in resumable and row['status'] == 'passed' and evidence['verified'])
        if row['source'] in incomplete else row['status'] not in ('not_run', 'running', 'interrupted')
        for row in newest.values())
    passed = all(row['status'] == 'passed' for row in newest.values())
    merged = len(sources) > 1
    status = ('passed' if passed else 'failed') if complete else 'incomplete'
    combined = dict(sources=sources, merged=merged, complete=complete, status=status,
                    full_run=not merged and report['full_run'], selected=list(newest),
                    results=list(newest.values()), verification=evidence)
    expected = {name for name, _ in runner.commands('julia')}
    combined['coverage'] = dict(complete=set(newest) == expected, missing=sorted(expected - set(newest)),
                                unexpected=sorted(set(newest) - expected))
    if shards:
        count = shards[0]['count']
        indices = sorted(s['index'] for s in shards)
        consistent = len(shards) == len(sources) and all(
            dict(s, index=1) == dict(shards[0], index=1) for s in shards)
        combined['shards'] = dict(count=count, indices=indices, consistent=consistent,
                                  complete=consistent and indices == list(range(1, count+1)))
        if consistent:
            # Retain the validated assignment inputs for replay against a forecast.
            combined['shards']['suites'] = shards[0]['suites']
            if 'seconds' in shards[0]:
                combined['shards']['seconds'] = shards[0]['seconds']
    # Read the local copies next to summary.json. Its absolute log paths
    # may refer to an earlier directory, e.g. after archiving a run.
    runner.add_test_counts(combined)
    timed = sorted((r for r in newest.values() if 'seconds' in r),
                   key=lambda r: r['seconds'], reverse=True)
    combined['timing'] = dict(slowest=[r['suite'] for r in timed],
                              unavailable=[name for name, r in newest.items() if 'seconds' not in r])
    if attempts:
        combined['attempts'] = attempt_history(histories, inputs)
    if plan_retry:
        combined['retry'] = dict(unfinished_sources=sorted(incomplete - resumable))
    return combined


def needs_confirmation(events):
    """Two distinct, timed passes after the last failure on the retained input."""
    digest = events[-1].get('input_sha256')
    pending = 0
    for event in events:
        if event['kind'] not in ('first', 'repeat') or event['input_sha256'] != digest:
            continue
        if event['status'] in ('failed', 'timeout'):
            pending = 2
        elif event['status'] == 'passed' and pending:
            pending -= 1
    return pending == 1


def plan_retry(report, args):
    """Plan a minimal replacement for each retained row, then recheck the union."""
    coverage = report['coverage']
    if coverage['unexpected']:
        raise ValueError('cannot retry suites outside the current matrix: ' + ', '.join(coverage['unexpected']))
    plan = report['retry']
    sources = {s['source']: s for s in report['verification']['sources']}
    rows = {r['suite']: r for r in report['results']}
    histories = report.get('attempts', {}).get('suites', {})
    missing = set(coverage['missing']) if args.require_all else set()
    for scope in ('profile', 'changes'):
        missing.update(coverage.get(scope, {}).get('missing', []))
    reasons = {}
    for name, _ in runner.commands('julia'):
        if name in missing:
            reasons[name] = ['not_selected']
        elif name in rows:
            row = rows[name]
            source = sources[row['source']]
            issues = []
            if row['source'] in plan['unfinished_sources']:
                issues.append('not_finalized')
            if source['status'] != 'stable':
                issues.append('inputs_' + source['status'])
            elif source['different_files']:
                issues.append('inputs_different')
            if row['status'] != 'passed':
                issues.append('not_passed')
            if row['log_status'] != 'verified':
                issues.append('log_' + row['log_status'])
            if name in report['test_counts']['unavailable']:
                issues.append('counts_unavailable')
            if (not issues and args.confirm_recovered and name in histories
                    and needs_confirmation(histories[name]['events'])):
                issues.append('confirm_recovered')
            if issues:
                reasons[name] = issues
    # Keep the policy explicit even for empty plans, which have no commands
    # from which an offline reader could infer the requested scope.
    plan.update(require_all=args.require_all, confirm_recovered=args.confirm_recovered,
                suites=list(reasons), reasons=reasons, run=None, verify=None)
    if not reasons:
        return

    # Only CLI arguments and known suite names enter these commands. Never
    # replay archived commands, paths, or a revision from a summary file.
    def argument_path(value):
        if os.getcwd() != os.fspath(runner.ROOT):
            return os.path.join(os.getcwd(), value)
        return os.path.join('.', value) if value.startswith('-') else value

    path = pathlib.Path(args.plan_retry)
    # check_all resolves paths before creating the output. A non-existent
    # prefix like "missing/../retry" will still be absent when we read it
    # back. Resolve such prefixes now, keeping the final symlink check.
    if any(p.name == '..' and not p.is_dir() for p in (path, *path.parents)):
        path = path.resolve() if path.name == '..' else path.parent.resolve() / path.name
    if path.is_symlink() or path.resolve().exists() or any(
            (p.exists() or p.is_symlink()) and not p.is_dir() for p in path.parents):
        raise ValueError('--plan-retry needs a new output directory under a valid parent')
    output = argument_path(str(path))
    plan['run'] = ['python3', 'scripts/check_all.py', '--only', ','.join(reasons), '--output', output]
    verify_args = ['python3', 'scripts/check_report.py', '--current', '--attempts']
    if args.require_all:
        verify_args.append('--require-all')
    if args.require_profile:
        verify_args += ['--require-profile', args.require_profile]
    if 'changes' in coverage:
        verify_args += ['--require-changed-since', coverage['changes']['base']]
        if args.changed_profile:
            verify_args += ['--changed-profile', args.changed_profile]
    plan['verify'] = [*verify_args, *map(argument_path, args.reports), output]


def verified_timings(report, flag):
    if report['status'] != 'passed' or not report['verification']['verified']:
        raise ValueError(f'{flag} requires passing suites, matching stable inputs and verified logs')
    if report['test_counts']['unavailable']:
        raise ValueError(f'{flag} has missing counts: ' + ', '.join(report['test_counts']['unavailable']))
    rows = {row['suite']: row for row in report['results']}
    for name, row in rows.items():
        if 'seconds' not in row or 'jobs' not in row:
            raise ValueError(f'{flag} has invalid duration or concurrency for {name}')
    return rows


def sampled_history(suites, balance_from, sample_from, statistic):
    """Keep individual observations. Different runs can cover the same suite."""
    samples = {n: [] for n in suites}
    seen, sources, jobs = set(), [], set()
    for index, path in enumerate([balance_from, *sample_from], 1):
        report = summarize([path], sample=True)
        rows = verified_timings(report, '--sample-from')
        if index == 1:
            baseline = report
            if not set(suites) <= rows.keys():
                raise ValueError('--balance-from must cover each selected suite')
        else:
            compare_times(report, baseline)
        digest = report['verification']['sources'][0]['sha256']
        concurrency = report['results'][0]['jobs']
        sources.append(dict(path=report['sources'][0], input_sha256=digest, jobs=concurrency))
        for name in suites:
            if name not in rows:
                continue
            row = rows[name]
            # Copies and overlapping exports must not weight a measurement twice.
            key = (name, digest, row['log_sha256'], row['seconds'])
            if key in seen:
                raise ValueError(f'duplicate --sample-from measurement for {name}: {path}')
            seen.add(key)
            jobs.add(concurrency)
            notes = [] if index == 1 else report['timing']['comparison']['suites'][name]['notes']
            samples[name].append(dict(source=index, seconds=row['seconds'],
                                      log_sha256=row['log_sha256'], notes=notes))

    seconds, stats = {}, {}
    multiple = sum(len(v) > 1 for v in samples.values())
    if not multiple:
        raise ValueError('--sample-from does not cover any selected suite')
    for name, observations in samples.items():
        values = [o['seconds'] for o in observations]
        # Avoid overflow when averaging the middle two large finite values.
        median = float(statistics.median(map(Fraction, values)))
        seconds[name] = max(values) if statistic == 'max' else median
        stats[name] = dict(count=len(values), observations=observations, median_seconds=median,
                           min_seconds=min(values), max_seconds=max(values),
                           spread_seconds=max(values)-min(values))
    history = dict(verified=True, seconds=seconds, jobs=jobs.pop() if len(jobs) == 1 else None,
                   samples=dict(statistic=statistic, sources=sources, suites=stats, multiple=multiple))
    return history, baseline, None


def shard_history(suites, balance_from, refresh_from=(), sample_from=(), statistic=None):
    """Build a timing-only selection without merging evidence across revisions."""
    if sample_from:
        return sampled_history(suites, balance_from, sample_from, statistic or 'median')
    baseline = summarize([balance_from])
    rows = {r['suite']: r for r in baseline['results']}
    if not baseline['complete'] or any(rows.get(n, {}).get('status') != 'passed' for n in suites):
        raise ValueError('--balance-from needs a completed report with each selected suite passing')
    seconds = {n: rows[n].get('seconds') for n in suites}
    # Validate the whole baseline, including entries that may be refreshed.
    runner.shard_names(dict(count=1, suites=suites, seconds=seconds, index=1))
    verified = (baseline['verification']['inputs'] == 'matched'
                and all(rows[n]['log_status'] == 'verified'
                        and n not in baseline['test_counts']['unavailable'] for n in suites))
    history = dict(jobs=rows[suites[0]].get('jobs'), seconds=seconds, verified=verified)
    if not refresh_from:
        return history, baseline, None
    if not verified or history['jobs'] is None:
        raise ValueError('--refresh-from requires verified baseline inputs, logs, counts and concurrency')
    fresh = summarize(refresh_from, refresh=True)
    latest = verified_timings(fresh, '--refresh-from')
    compare_times(fresh, baseline)
    updates = {}
    for name in suites:
        if name in latest:
            row = latest[name]
            pair = fresh['timing']['comparison']['suites'][name]
            updates[name] = dict(pair, source=row['source'], jobs=row['jobs'],
                                 prior_seconds=seconds[name], seconds=row['seconds'])
            seconds[name] = row['seconds']
    if not updates:
        raise ValueError('--refresh-from does not cover any selected suite')
    history['refresh'] = dict(baseline=baseline['sources'][0], baseline_jobs=history['jobs'],
                              baseline_input_sha256=baseline['verification']['sources'][0]['sha256'],
                              input_sha256=fresh['verification']['sources'][0]['sha256'],
                              sources=fresh['sources'], updates=updates,
                              ignored=sorted(set(latest) - set(suites)))
    jobs = {latest.get(n, rows[n])['jobs'] for n in suites}
    history['jobs'] = jobs.pop() if len(jobs) == 1 else None
    return history, baseline, fresh


def duration(value, *, signed=False):
    if value is None:
        return '-'
    precision = '.3g' if 0 < abs(value) < 0.01 or abs(value) >= 1e6 else '.2f'
    return format(value, ('+' if signed else '') + precision)


def print_table(report, order=None):
    inputs = {s['source']: s for s in report['verification']['sources']}
    for i, source in enumerate(report['sources'], 1):
        suffix = inputs.get(i, {}).get('sha256', '')[:12]
        print(f'[{i}] {source}' + (f'  {suffix}' if suffix else ''))
    comparison = report['timing'].get('comparison')
    pairs = comparison['suites'] if comparison else {}
    rows = report['results']
    if order == 'slowest':
        rows = sorted(rows, key=lambda r: r.get('seconds', -1), reverse=True)
    elif order == 'delta':
        rows = sorted(rows, key=lambda r: pairs[r['suite']].get('delta_seconds', -float('inf')),
                      reverse=True)
    if comparison:
        print('Baseline: ' + ', '.join(comparison['baseline']['sources']))
    print(f'{"suite":<24} {"status":<14} {"passed":>8} {"seconds":>10}  source' +
          ('   delta (s)  differing or unknown settings / unavailable reason' if comparison else ''))
    for row in rows:
        passed = row.get('test_counts', {}).get('passed', '-')
        extra = ''
        if comparison:
            pair = pairs[row['suite']]
            delta = duration(pair.get('delta_seconds'), signed=True)
            note = pair.get('reason') or ', '.join(pair['notes'])
            extra = f'  {delta:>10}  {note}'.rstrip()
        print(f'{row["suite"]:<24} {row["status"]:<14} {passed:>8} '
              f'{duration(row.get("seconds")):>10}  [{row["source"]}]{extra}')
    print('Suite times may overlap. Host load, compiler cache and Julia version are not checked.')
    if comparison:
        print('Delta = current minus baseline. Only successful pairs with stable inputs, '
              'verified logs and available required counts are compared.')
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
    if 'shards' in report:
        shards = report['shards']
        print(f'Shards {shards["indices"]} of {shards["count"]}, '
              f'consistent={shards["consistent"]}, complete={shards["complete"]}')
    print(f'passed={counts["passed"]} broken={counts["broken"]} skipped={counts["skipped"]} '
          f'expected_failures={counts["expected_failures"]}')
    if counts['unavailable']:
        print('Count unavailable for ' + ', '.join(counts['unavailable']))
    if counts['other']:
        print('Outside assertion totals ' + ', '.join(counts['other']))
    if 'attempts' in report:
        history = report['attempts']
        print(f"Repeated selections: {len(history['suites'])} suites, {history['repeat_count']} "
              f"verified repeats, {duration(history['repeat_seconds'])}s summed suite time (may overlap).")
        print(f"After a verified pass on the same inputs: {history['after_pass_count']} repeats, "
              f"{duration(history['after_pass_seconds'])}s.")
        print('In supplied order. Only first/repeat events inform outcomes. '
              'Recovery requires the same input digest. Final results alone determine acceptance.')
        for name, data in history['suites'].items():
            print(f"  {name}: {data['outcome']}")
            for e in data['events']:
                origin = e.get('input_sha256', e['input_status'])[:12]
                kind = f"duplicate of [{e['duplicate_of']}]" if 'duplicate_of' in e else e['kind']
                print(f"    [{e['source']}] {e['status']} {duration(e.get('seconds'))}s "
                      f"jobs={e.get('jobs','-')} inputs={origin} log={e['log_status']} {kind}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+', help='output directories or summary.json files, oldest first')
    parser.add_argument('--json', action='store_true', help='write the combined report to stdout')
    parser.add_argument('--attempts', action='store_true',
                        help='audit repeated selections and their timing without changing acceptance')
    parser.add_argument('--plan-retry', metavar='OUTPUT',
                        help='suggest a merged retry in a new directory and recheck command (implies --current)')
    parser.add_argument('--confirm-recovered', action='store_true',
                        help='also suggest confirming a single pass after failure (requires --plan-retry)')
    parser.add_argument('--baseline', action='append', metavar='REPORT',
                        help='compare elapsed seconds with a previous run (repeat for shards, oldest first)')
    parser.add_argument('--sort', choices=('slowest', 'delta'),
                        help='sort the text table by descending elapsed seconds or increase vs --baseline')
    parser.add_argument('--verify', action='store_true',
                        help='require matching stable inputs and verified logs for all retained suites')
    parser.add_argument('--current', action='store_true',
                        help='also require matching inputs in this checkout (implies --verify)')
    parser.add_argument('--require-all', action='store_true',
                        help='require the exact current suite list, including across merged reports')
    parser.add_argument('--require-profile', choices=runner.PROFILES,
                        help='require coverage of every suite in this profile, allowing extra suites')
    parser.add_argument('--require-changed-since', metavar='REV',
                        help='require current verified results for suites affected since Git REV (implies --current)')
    parser.add_argument('--changed-profile', choices=runner.PROFILES,
                        help='limit --require-changed-since to suites within this profile')
    parser.add_argument('--require-shards', action='store_true',
                        help='require exactly one report for each shard of one selection plan')
    args = parser.parse_args(argv)
    if args.sort and args.json:
        parser.error('--sort applies to the text table only')
    if args.sort == 'delta' and not args.baseline:
        parser.error('--sort delta requires --baseline')
    if args.changed_profile and args.require_changed_since is None:
        parser.error('--changed-profile requires --require-changed-since')
    if args.confirm_recovered and args.plan_retry is None:
        parser.error('--confirm-recovered requires --plan-retry')
    if args.plan_retry is not None:
        if args.require_shards:
            parser.error('--plan-retry cannot mix a separate retry into --require-shards')
        args.current = True
        args.attempts = args.attempts or args.confirm_recovered
    changes = None
    try:
        if args.require_changed_since is not None:
            # Compute this from the checkout, never from an archived path list or revision.
            args.current = True
            changes = runner.change_plan(args.require_changed_since, args.changed_profile)
        report = summarize(args.reports, current=args.current, attempts=args.attempts,
                           plan_retry=args.plan_retry is not None)
        if args.baseline:
            compare_times(report, summarize(args.baseline))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    missing_shards = args.require_shards and not report.get('shards', {}).get('complete')
    missing_profile = []
    if args.require_profile:
        missing_profile = sorted(set(runner.PROFILES[args.require_profile]) - set(report['selected']))
        report['coverage']['profile'] = dict(name=args.require_profile, missing=missing_profile,
                                             complete=not missing_profile)
    missing_changes = []
    if changes is not None:
        missing_changes = [name for name in changes['suites'] if name not in report['selected']]
        report['coverage']['changes'] = dict(changes, missing=missing_changes, complete=not missing_changes)
    if args.plan_retry is not None:
        try:
            plan_retry(report, args)
        except (ValueError, OSError, RuntimeError) as error:
            parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print_table(report, args.sort)
        if changes is not None:
            print(f'Since {changes["base"][:12]} ({changes["profile"] or "all"}), '
                  f'{len(changes["files"])} changed inputs, {len(changes["suites"])} affected suites')
            if missing_changes:
                print('Missing affected suites: ' + ', '.join(missing_changes))
        if missing_shards:
            print('Expected one report per shard of the same plan.')
        if missing_profile:
            print(f'Missing suites for {args.require_profile}: ' + ', '.join(missing_profile))
        if (args.verify or args.current) and not report['verification']['verified']:
            print('Verification failed. Check input and log statuses above.')
        if args.require_all and not report['coverage']['complete']:
            for kind in ('missing', 'unexpected'):
                if report['coverage'][kind]:
                    print('Suites ' + kind + ' ' + ', '.join(report['coverage'][kind]))
        if 'retry' in report:
            plan = report['retry']
            print(f"Suggested retries: {len(plan['suites'])}. No tests were started.")
            if plan['suites']:
                for name, issues in plan['reasons'].items():
                    print(f"  {name}: " + ', '.join(issues))
                print('From the repository root, run and then verify (POSIX shell):')
                print(shlex.join(plan['run']))
                print(shlex.join(plan['verify']))
    verification = report['verification']
    damaged = (set(verification['logs']) & {'missing', 'invalid', 'changed'} or
               verification['inputs'] == 'invalid')
    return int(report['status'] != 'passed' or bool(report['test_counts']['unavailable'])
               or bool(damaged) or ((args.verify or args.current) and not verification['verified'])
               or missing_shards or bool(missing_profile) or bool(missing_changes)
               or (args.require_all and not report['coverage']['complete']))


if __name__ == '__main__':
    raise SystemExit(main())
