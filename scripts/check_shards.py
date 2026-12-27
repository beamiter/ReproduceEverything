#!/usr/bin/env python3
"""Forecast, budget and replay the two check_all.py shard strategies."""

import argparse
import heapq
import json
import math
import os
import shlex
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


def replay(args, result, plans, baseline, fresh):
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
    check_report.compare_times(report, baseline)
    pairs = report['timing']['comparison']['suites']
    if fresh is not None:
        # Compare each updated suite with its own source's settings and counts.
        check_report.compare_times(report, fresh)
        refreshed = report['timing']['comparison']['suites']
        for name in result['history']['refresh']['updates']:
            pairs[name] = refreshed[name]
    times = {}
    samples = result['history'].get('samples')
    for row in report['results']:
        name = row['suite']
        if 'reason' in pairs[name]:
            raise ValueError(f"cannot compare {name}: {pairs[name]['reason']}")
        if row.get('jobs') != args.jobs:
            raise ValueError(f'--actual concurrency for {name} does not match --jobs')
        times[name] = row['seconds']
        if samples:
            # Deltas use the actual scheduling estimate. Keep differences from
            # *all* its observations, including the original baseline.
            observations = samples['suites'][name]['observations']
            notes = {note for obs in observations for note in obs['notes']}
            pairs[name] = dict(delta_seconds=times[name] - result['history']['seconds'][name],
                               notes=sorted(notes.union(pairs[name]['notes'])))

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


def assignments(suites, seconds, count):
    common = dict(count=count, suites=suites)
    return dict(round_robin=common, balanced=dict(common, seconds=seconds))


def suggested_commands(args, suites, choice):
    """Freeze dynamic selections. Never copy commands or paths from a report."""
    def argument_path(value):
        # Commands are run from the repository root, even when the planner
        # was called from elsewhere. Preserve the caller's relative paths.
        if os.getcwd() != os.fspath(runner.ROOT):
            return os.path.join(os.getcwd(), value)
        # Keep relative file names starting with '-' out of argparse's options.
        return os.path.join('.', value) if value.startswith('-') else value

    count = choice['count']
    common = ['--only', ','.join(suites), '--jobs', str(args.jobs)]
    history = ['--balance-from', argument_path(args.balance_from)]
    for source in args.refresh_from or ():
        history.extend(['--refresh-from', argument_path(source)])
    if args.sample_from:
        history.extend(['--sample-from', *map(argument_path, args.sample_from),
                        '--statistic', args.statistic or 'median'])
    balanced = history if choice['strategy'] == 'balanced' else []
    root = argument_path(args.output_root) if args.output_root else '../ci-shards'
    outputs = [os.path.join(root, f'part-{i}') for i in range(1, count + 1)]
    commands = [['python3', 'scripts/check_all.py', *common, '--shard', f'{i}/{count}',
                 *balanced, '--output', path] for i, path in enumerate(outputs, 1)]
    verify = ['python3', 'scripts/check_shards.py', *common, '--count', str(count),
              *history, '--actual', *outputs, '--current']
    return commands, verify


def budget(args, suites, seconds):
    # More shards do not always reduce the peak, especially with --jobs > 1.
    limit = min(args.max_count, len(suites))
    candidates = []
    target = args.target_seconds
    for count in range(1, limit + 1):
        for strategy, plan in assignments(suites, seconds, count).items():
            peak = estimate(plan, seconds, args.jobs)['peak_seconds']
            candidates.append(dict(count=count, strategy=strategy, peak_seconds=peak,
                                   meets_target=None if target is None else peak <= target))

    # Stable ties prefer round robin, which needs no historical file at execution.
    within = [c for c in candidates if c['meets_target']]
    if within:
        choice = min(within, key=lambda c: (c['count'], c['peak_seconds']))
    else:
        choice = min(candidates, key=lambda c: (c['peak_seconds'], c['count']))
    longest = max(suites, key=seconds.get)
    average = sum(map(Fraction, seconds.values())) / (limit * args.jobs)
    constraint = None
    if choice['meets_target'] is False:
        if seconds[longest] > target:
            constraint = 'longest_suite'
        elif average > target:
            constraint = 'total_work'
        else:
            constraint = 'assignment'
    commands, verify = suggested_commands(args, suites, choice)
    return dict(max_count=args.max_count, target_seconds=target, candidates=candidates,
                recommendation=choice, constraint=constraint,
                longest_suite=longest, longest_seconds=seconds[longest],
                lower_bound_seconds=float(max(Fraction(seconds[longest]), average)),
                commands=commands, verify_command=verify)


def forecast(args):
    suites = selection(args)
    result = dict(count=args.count or 0, jobs=args.jobs, suites=suites, plans={})
    if not suites:
        if args.actual:
            raise ValueError('no selected suites for --actual')
        return result
    history, baseline, fresh = check_report.shard_history(suites, args.balance_from, args.refresh_from,
                                                         args.sample_from, args.statistic)
    result['history'] = history
    seconds = history['seconds']
    if args.max_count is not None:
        result['budget'] = budget(args, suites, seconds)
        result['count'] = result['budget']['recommendation']['count']
    plans = assignments(suites, seconds, result['count'])
    result['plans'] = {key: estimate(plan, seconds, args.jobs) for key, plan in plans.items()}
    if 'budget' in result:
        choice = result['budget']['recommendation']
        shards = result['plans'][choice['strategy']]['shards']
        result['budget']['bottleneck_shards'] = [
            s['index'] for s in shards if s['estimated_seconds'] == choice['peak_seconds']]
    if args.actual:
        result['actual'] = replay(args, result, plans, baseline, fresh)
    return result


def print_budget(data):
    fmt = check_report.duration
    target = data['target_seconds']
    print(f"Up to {data['max_count']} shards. Estimated peak in seconds:")
    print('  Shards    Round robin    Balanced')
    candidates = data['candidates']
    for plain, balanced in zip(candidates[::2], candidates[1::2]):
        print(f"  {plain['count']:6} {fmt(plain['peak_seconds']):>14} {fmt(balanced['peak_seconds']):>11}")
    choice = data['recommendation']
    reason = 'Fastest estimate'
    if target is not None:
        reason = (f'Target {target:g}s met in model with fewest shards' if choice['meets_target']
                  else f'Target {target:g}s unreachable in model. Fastest estimate')
    print(f"{reason}: {choice['count']} x {choice['strategy']}, {fmt(choice['peak_seconds'])}s.")
    if data['constraint']:
        reasons = dict(longest_suite='A single suite exceeds the target.',
                       total_work='Total work exceeds available worker time even with perfect scheduling.',
                       assignment='Neither strategy reaches the target at any allowed shard count.')
        print(reasons[data['constraint']])
    indices = ', '.join(map(str, data['bottleneck_shards']))
    print(f"Bottleneck shards: {indices}. Longest suite: {data['longest_suite']} "
          f"({fmt(data['longest_seconds'])}s). Lower bound: {fmt(data['lower_bound_seconds'])}s.")


def print_samples(history):
    fmt = check_report.duration
    samples = history['samples']
    stats = samples['suites']
    print(f"Using {samples['statistic']} per suite. Multiple observations: {samples['multiple']}/{len(stats)}.")
    for i, source in enumerate(samples['sources'], 1):
        print(f"Sample [{i}]: {source['path']!r} (jobs {source['jobs']}, inputs {source['input_sha256'][:12]})")
    print('Largest ranges first. Observations include the baseline [1].')
    for name, row in sorted(stats.items(), key=lambda item: -item[1]['spread_seconds']):
        values = ', '.join(f"[{o['source']}] {fmt(o['seconds'])}s" for o in row['observations'])
        notes = sorted({note for o in row['observations'] for note in o['notes']})
        suffix = ', differences: ' + ', '.join(notes) if notes else ''
        print(f"  {name}: {fmt(history['seconds'][name])}s (n={row['count']}, "
              f"range {fmt(row['spread_seconds'])}s) from {values}{suffix}")
    print('Observed ranges are not time bounds. Shards on a shared host may compete for resources.')


def print_plan(result):
    if not result['suites']:
        print('No suites to plan.')
        return
    fmt = check_report.duration
    history = result['history']
    historical_jobs = history['jobs'] or ('mixed' if 'refresh' in history or 'samples' in history else 'unknown')
    print(f"Suites: {len(result['suites'])}. Shards: {result['count']}. Jobs/shard: {result['jobs']}. "
          f"Historical jobs: {historical_jobs}.")
    if 'samples' in history:
        print_samples(history)
    if 'refresh' in history:
        refresh = history['refresh']
        print(f"Baseline: {refresh['baseline']!r} (jobs {refresh['baseline_jobs']})")
        for i, source in enumerate(refresh['sources'], 1):
            print(f"Refresh [{i}]: {source!r}")
        updates = refresh['updates']
        print(f"Updated {len(updates)} suite times, kept {len(result['suites']) - len(updates)} from baseline.")
        for name, row in updates.items():
            notes = ', '.join(row['notes']) or 'none'
            print(f"  [{row['source']}] {name}: {fmt(row['prior_seconds'])}s -> {fmt(row['seconds'])}s "
                  f"({fmt(row['delta_seconds'], signed=True)}s), jobs {row['jobs']}, differences: {notes}")
        if refresh['ignored']:
            print('Outside selection: ' + ', '.join(refresh['ignored']))
    if not history['verified']:
        print('Historical evidence incomplete or unverified. Use for planning only.')
    if history['jobs'] != result['jobs']:
        print('Historical concurrency differs or is unknown. Suite times may change.')
    print('Estimated seconds from suite times, excluding scheduling overhead. No wall time measured.')
    if 'budget' in result:
        print_budget(result['budget'])
    for key, plan in result['plans'].items():
        flags = '--balance-from and --refresh-from' if 'refresh' in history else '--balance-from'
        if 'samples' in history:
            flags = '--balance-from, --sample-from and --statistic'
        option = f' (with {flags})' if key == 'balanced' else f' (omit {flags})'
        print(f"{key}{option}: peak {fmt(plan['peak_seconds'])}s, imbalance {plan['imbalance_percent']:.2f}%")
        for row in plan['shards']:
            print(f"  --shard {row['index']}/{result['count']}  estimate {fmt(row['estimated_seconds'])}s"
                  f"  sum {fmt(row['sum_seconds'])}s  " + ', '.join(row['suites']))
    if 'budget' in result:
        print('Run each shard separately from the repository root (POSIX shell):')
        for command in result['budget']['commands']:
            print(shlex.join(command))
        print('Replay after all shards finish:')
        print(shlex.join(result['budget']['verify_command']))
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
    counts = parser.add_mutually_exclusive_group(required=True)
    counts.add_argument('--count', type=int, help='fixed number of CI shards')
    counts.add_argument('--max-count', type=int, help='search up to this many shards for the fastest plan')
    parser.add_argument('--target-seconds', type=float, help='prefer the fewest shards meeting this estimated peak')
    parser.add_argument('--output-root', help='directory for suggested commands (default: ../ci-shards)')
    parser.add_argument('--jobs', type=runner.positive_jobs, default=1, help='workers per shard (default: 1)')
    parser.add_argument('--balance-from', required=True, metavar='REPORT', help='historical runner report')
    runner.history_options(parser)
    parser.add_argument('--actual', nargs='+', metavar='REPORT', help='replay a complete set of verified shards')
    parser.add_argument('--current', action='store_true', help='require --actual inputs to match this checkout')
    parser.add_argument('--json', action='store_true', help='write the full plan to stdout')
    args = parser.parse_args(argv)
    if args.count is not None and args.count < 1:
        parser.error('--count must be positive')
    if args.max_count is not None:
        if args.max_count < 1:
            parser.error('--max-count must be positive')
        if args.actual:
            parser.error('--actual requires a fixed --count')
    elif args.target_seconds is not None or args.output_root is not None:
        parser.error('--target-seconds and --output-root require --max-count')
    if args.target_seconds is not None and not 0 < args.target_seconds < math.inf:
        parser.error('--target-seconds must be finite and positive')
    if args.changed_since is not None and (args.only is not None or args.retry_from is not None):
        parser.error('--changed-since cannot be used with --only or --retry-from')
    if args.current and not args.actual:
        parser.error('--current requires --actual')
    if args.statistic and not args.sample_from:
        parser.error('--statistic requires --sample-from')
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
