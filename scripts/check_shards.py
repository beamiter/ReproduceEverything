#!/usr/bin/env python3
"""Forecast both check_all.py shard strategies and replay verified suite times."""

import argparse
import heapq
import json
from fractions import Fraction

if __package__:
    from . import check_all as runner, check_report
else:
    import check_all as runner
    import check_report


def selection(args):
    rows = runner.commands('julia')
    if args.retry_from is not None:
        rows = runner.retry_commands(rows, args.retry_from)
    elif args.changed_since is not None:
        changed = runner.change_plan(args.changed_since, args.profile)
        rows = [row for row in rows if row[0] in changed['suites']]
    else:
        only = ','.join(runner.PROFILES[args.profile]) if args.profile else args.only
        rows = runner.select_commands(rows, only)
    return [name for name, _ in rows]


def estimate(plan, seconds, jobs):
    """Start the next suite in matrix order whenever a worker becomes free."""
    shards, peaks = [], []
    for index in range(1, plan['count'] + 1):
        names = runner.shard_names(dict(plan, index=index))
        workers = [Fraction(0)] * min(jobs, len(names))
        for name in names:
            heapq.heapreplace(workers, workers[0] + Fraction(seconds[name]))
        peaks.append(max(workers))
        shards.append(dict(index=index, suites=names, sum_seconds=float(sum(workers)),
                           estimated_seconds=float(peaks[-1])))
    peak = max(peaks)
    imbalance = (peak * len(peaks) / sum(peaks) - 1) * 100
    return dict(shards=shards, peak_seconds=float(peak), imbalance_percent=float(imbalance))


def replay(args, result, plans, history):
    report = check_report.summarize(args.actual, current=args.current)
    shards = report.get('shards', {})
    if not shards.get('complete'):
        raise ValueError('--actual needs exactly one report per shard of a single plan')
    strategy = 'balanced' if 'seconds' in shards else 'round_robin'
    plan = plans[strategy]
    if any(shards[key] != value for key, value in plan.items()):
        raise ValueError('--actual does not match the planned selection, shard count or historical times')
    if report['status'] != 'passed' or not report['verification']['verified']:
        raise ValueError('--actual needs completed, passing shards with matching inputs and verified logs')
    check_report.compare_times(report, history)
    pairs = report['timing']['comparison']['suites']
    times = {}
    for row in report['results']:
        name = row['suite']
        if 'reason' in pairs[name]:
            raise ValueError(f"cannot compare {name}: {pairs[name]['reason']}")
        if row.get('jobs') != args.jobs:
            raise ValueError(f'--actual concurrency for {name} does not match --jobs')
        times[name] = row['seconds']

    # The original plan determines membership even when recorded timings
    # would have put a suite on a different shard.
    actual = estimate(plan, times, args.jobs)
    forecast = result['plans'][strategy]
    for row, prior in zip(actual['shards'], forecast['shards']):
        row['delta_seconds'] = row['estimated_seconds'] - prior['estimated_seconds']
    actual.update(strategy=strategy, current=args.current,
                  peak_delta_seconds=actual['peak_seconds'] - forecast['peak_seconds'],
                  measurements={n: dict(pairs[n], seconds=times[n]) for n in plan['suites']})
    return actual


def forecast(args):
    suites = selection(args)
    result = dict(count=args.count, jobs=args.jobs, suites=suites, plans={})
    if not suites:
        if args.actual:
            raise ValueError('no selected suites for --actual')
        return result
    history = check_report.summarize([args.balance_from])
    rows = {r['suite']: r for r in history['results']}
    if not history['complete'] or any(rows.get(n, {}).get('status') != 'passed' for n in suites):
        raise ValueError('--balance-from needs a completed report with each selected suite passing')
    seconds = {n: rows[n].get('seconds') for n in suites}
    verified = (history['verification']['inputs'] == 'matched'
                and all(rows[n]['log_status'] == 'verified'
                        and n not in history['test_counts']['unavailable'] for n in suites))
    result['history'] = dict(jobs=rows[suites[0]].get('jobs'), seconds=seconds, verified=verified)
    common = dict(count=args.count, suites=suites)
    plans = dict(round_robin=common, balanced=dict(common, seconds=seconds))
    # Validate timings before using them in either simulation.
    runner.shard_names(dict(plans['balanced'], index=1))
    result['plans'] = {key: estimate(plan, seconds, args.jobs) for key, plan in plans.items()}
    if args.actual:
        result['actual'] = replay(args, result, plans, history)
    return result


def print_plan(result):
    if not result['suites']:
        print('No suites to plan.')
        return
    fmt = check_report.duration
    history = result['history']
    print(f"Suites: {len(result['suites'])}. Shards: {result['count']}. Jobs/shard: {result['jobs']}. "
          f"Historical jobs: {history['jobs'] or 'unknown'}.")
    if not history['verified']:
        print('Historical evidence incomplete or unverified. Use for planning only.')
    if history['jobs'] != result['jobs']:
        print('Historical concurrency differs or is unknown. Suite times may change.')
    print('Estimated seconds from suite times, excluding scheduling overhead. No wall time measured.')
    for key, plan in result['plans'].items():
        option = ' (with --balance-from)' if key == 'balanced' else ' (omit --balance-from)'
        print(f"{key}{option}: peak {fmt(plan['peak_seconds'])}s, imbalance {plan['imbalance_percent']:.2f}%")
        for row in plan['shards']:
            print(f"  --shard {row['index']}/{result['count']}  estimate {fmt(row['estimated_seconds'])}s"
                  f"  sum {fmt(row['sum_seconds'])}s  " + ', '.join(row['suites']))
    if 'actual' in result:
        actual = result['actual']
        print(f"Verified {actual['strategy']} replay: peak {fmt(actual['peak_seconds'])}s "
              f"({fmt(actual['peak_delta_seconds'], signed=True)}s), imbalance {actual['imbalance_percent']:.2f}%")
        for row in actual['shards']:
            print(f"  --shard {row['index']}/{result['count']}  replay {fmt(row['estimated_seconds'])}s"
                  f"  delta {fmt(row['delta_seconds'], signed=True)}s  sum {fmt(row['sum_seconds'])}s")
        notes = sorted({note for pair in actual['measurements'].values() for note in pair['notes']})
        if notes:
            print('Different or unknown timing conditions: ' + ', '.join(notes))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--only', help='comma-separated suite names (default: full matrix)')
    group.add_argument('--profile', choices=runner.PROFILES)
    group.add_argument('--retry-from', metavar='REPORT', help='use the same pending selection as check_all.py')
    parser.add_argument('--changed-since', metavar='REV', help='limit to affected suites, optionally in --profile')
    parser.add_argument('--count', type=int, required=True, help='number of CI shards')
    parser.add_argument('--jobs', type=runner.positive_jobs, default=1, help='workers per shard (default: 1)')
    parser.add_argument('--balance-from', required=True, metavar='REPORT', help='historical runner report')
    parser.add_argument('--actual', nargs='+', metavar='REPORT', help='replay a complete set of verified shards')
    parser.add_argument('--current', action='store_true', help='require --actual inputs to match this checkout')
    parser.add_argument('--json', action='store_true', help='write the full plan to stdout')
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error('--count must be positive')
    if args.changed_since is not None and (args.only is not None or args.retry_from is not None):
        parser.error('--changed-since cannot be used with --only or --retry-from')
    if args.current and not args.actual:
        parser.error('--current requires --actual')
    try:
        result = forecast(args)
    except (ValueError, OSError, OverflowError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print_plan(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
