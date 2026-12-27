#!/usr/bin/env python3
"""Compare three duration estimates on the same independently measured shards."""

import argparse
import json
from fractions import Fraction

if __package__:
    from . import check_report, check_shards
else:
    import check_report
    import check_shards


def compare(plan, jobs, replay, seconds):
    # plan['seconds'] controls membership, never replace it with the times
    # under evaluation. Only the worker simulation uses the new estimates.
    predicted = check_shards.estimate(plan, seconds, jobs)
    delta = replay['peak_seconds'] - predicted['peak_seconds']
    suites = {}
    shards = predicted['shards']
    for row, measured in zip(shards, replay['shards']):
        row['delta_seconds'] = measured['estimated_seconds'] - row['estimated_seconds']
        for name in row['suites']:
            error = replay['measurements'][name]['seconds'] - seconds[name]
            suites[name] = dict(shard=row['index'], estimated_seconds=seconds[name], delta_seconds=error)
        largest = max(row['suites'], key=lambda n: suites[n]['delta_seconds'])
        row['largest_underestimate'] = largest if suites[largest]['delta_seconds'] > 0 else None

    def magnitude(row):
        return abs(row['delta_seconds'])
    predicted.update(
        peak_delta_seconds=delta,
        peak_delta_percent=float(100 * Fraction(delta) / Fraction(replay['peak_seconds'])),
        shard_mae_seconds=float(sum(Fraction(magnitude(s)) for s in shards) / len(shards)),
        largest_shard=max(shards, key=magnitude)['index'],
        largest_suite=max(plan['suites'], key=lambda n: magnitude(suites[n])),
        suites=suites,
        matches_assignment=seconds == plan['seconds'] if 'seconds' in plan else None)
    return predicted


def evaluate(args):
    report = check_report.summarize(args.holdout, current=args.current, holdout=True)
    plan = report.get('shards', {})
    if not plan.get('complete'):
        raise ValueError('--holdout needs exactly one report per shard of a single plan')
    rows = check_report.verified_timings(report, '--holdout')
    jobs = {row['jobs'] for row in rows.values()}
    if len(jobs) != 1:
        raise ValueError('--holdout requires the same concurrency on every shard')
    jobs = jobs.pop()
    suites = plan['suites']
    history, baseline, _ = check_report.sampled_history(suites, args.balance_from, args.sample_from, 'median')
    samples = history['samples']
    del samples['statistic']  # All methods use the same set of observations.
    del history['seconds']
    digest = report['verification']['sources'][0]['sha256']
    check_report.compare_times(report, baseline)
    pairs = report['timing']['comparison']['suites']
    times = {n: rows[n]['seconds'] for n in suites}
    measurements = {}
    for n in suites:
        notes = set(pairs[n]['notes'])
        for obs in samples['suites'][n]['observations']:
            source = samples['sources'][obs['source']-1]
            # The same measurement may also appear in a copied or split report.
            if (digest == source['input_sha256'] and obs['log_sha256'] == rows[n]['log_sha256']
                    and obs['seconds'] == times[n]):
                raise ValueError(f'--holdout measurement for {n} already used in history (source {obs["source"]})')
            notes.update(obs['notes'])
        measurements[n] = dict(seconds=times[n], log_sha256=rows[n]['log_sha256'], notes=sorted(notes))

    replay = check_shards.estimate(plan, times, jobs)
    replay.update(current=args.current, verified=True, input_sha256=digest, measurements=measurements)
    stats = samples['suites']
    inputs = dict(baseline={n: stats[n]['observations'][0]['seconds'] for n in suites},
                  median={n: stats[n]['median_seconds'] for n in suites},
                  max={n: stats[n]['max_seconds'] for n in suites})
    estimates = {method: compare(plan, jobs, replay, seconds) for method, seconds in inputs.items()}
    return dict(count=plan['count'], jobs=jobs, suites=suites, history=history, replay=replay,
                strategy='balanced' if 'seconds' in plan else 'round_robin', estimates=estimates)


def print_result(result):
    fmt = check_report.duration
    samples = result['history']['samples']
    replay = result['replay']
    print(f"Verified holdout: {len(result['suites'])} suites, {result['count']} {result['strategy']} shards. "
          f"Jobs/shard: {result['jobs']}. Multiple historical samples: {samples['multiple']} suites.")
    print(f"Replay peak: {fmt(replay['peak_seconds'])}s. Fixed membership and order. "
          "All peaks are simulations, not wall times.")
    print("Delta = replay minus estimate. Positive means underestimated. Percent of replay peak.")
    print("Method      Peak (s)    Delta (s)    Delta (%)    Shard MAE (s)")
    for name, data in result['estimates'].items():
        print(f"{name:<9} {fmt(data['peak_seconds']):>10} {fmt(data['peak_delta_seconds'], signed=True):>12} "
              f"{fmt(data['peak_delta_percent'], signed=True):>12} {fmt(data['shard_mae_seconds']):>16}")
    print("Shard    Replay (s)      Baseline        Median           Max")
    for i, shard in enumerate(replay['shards']):
        values = [d['shards'][i]['estimated_seconds'] for d in result['estimates'].values()]
        print(f"{i+1:5} {fmt(shard['estimated_seconds']):>13}" + ''.join(f'{fmt(t):>14}' for t in values))
    print("Largest absolute differences (signed):")
    for name, data in result['estimates'].items():
        row = data['shards'][data['largest_shard'] - 1]
        suite = data['largest_suite']
        item = data['suites'][suite]
        print(f"  {name}: shard {row['index']} {fmt(row['delta_seconds'], signed=True)}s, "
              f"{suite} on shard {item['shard']} {fmt(item['delta_seconds'], signed=True)}s")
    for shard in replay['shards']:
        if shard['estimated_seconds'] != replay['peak_seconds']:
            continue
        print(f"Largest suite underestimate on replay peak shard {shard['index']}:")
        for name, data in result['estimates'].items():
            worst = data['shards'][shard['index'] - 1]['largest_underestimate']
            miss = f"{worst} +{fmt(data['suites'][worst]['delta_seconds'])}s" if worst else 'none'
            print(f"  {name}: {miss}")
    notes = sorted({note for row in replay['measurements'].values() for note in row['notes']})
    if notes:
        print("Different or unknown timing conditions: " + ', '.join(notes))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--balance-from', required=True, metavar='REPORT', help='verified baseline covering all suites')
    parser.add_argument('--sample-from', required=True, nargs='+', action='extend', metavar='REPORT',
                        help='additional verified historical measurements (repeatable)')
    parser.add_argument('--holdout', required=True, nargs='+', action='extend', metavar='REPORT',
                        help='complete set of independent, verified shards')
    parser.add_argument('--current', action='store_true', help='also match holdout inputs to this checkout')
    parser.add_argument('--json', action='store_true', help='include per-suite estimates and source details')
    args = parser.parse_args(argv)
    try:
        result = evaluate(args)
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print_result(result)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
