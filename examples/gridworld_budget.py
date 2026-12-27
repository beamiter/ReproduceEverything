"""Replay verified transfer checkpoints with a worst-case detour limit on every start."""
import argparse
import itertools
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from check_gridworld_scale import LAYOUTS, neighbor, oracle, setup
from check_gridworld_stability import require
from gridworld_transfer import encode, verified_records

DEFAULT_BUDGETS = (0, 2, 4)


def diagnostics(layout, actions):
    """Replay each start independently, breaking ties in the archive's column-major order."""
    h, w, trap, cells, _ = setup(layout)
    require(len(actions) == len(cells) and all(a in '1234' for a in actions),
            f'invalid actions for {layout}')
    policy = dict(zip(cells, map(int, actions)))
    distances, _ = oracle(layout)
    successes = shortest = traps = cutoff = 0
    worst = None
    maximum = -1
    for start in cells:
        cell = start
        visited = set()
        while cell in policy and cell not in visited:
            visited.add(cell)
            cell = neighbor(cell, policy[cell], h, w)
        if cell == (h, w):
            extra = len(visited) - distances[start]
            successes += 1
            shortest += extra == 0
            if maximum is not None and extra > maximum:
                maximum, worst = extra, start
        else:
            traps += cell == trap
            cutoff += cell != trap
            # The first failed route takes precedence over any finite detour.
            if maximum is not None:
                maximum, worst = None, start
    return dict(successes=successes, shortest=shortest, traps=traps, cutoff=cutoff,
                max_extra_steps=maximum, worst_row=worst[0], worst_col=worst[1])


def _methods(budgets):
    budgets = tuple(budgets)
    require(budgets and all(type(b) is int and 0 <= b <= sys.maxsize for b in budgets),
            f'provide one or more integer budgets between 0 and {sys.maxsize}')
    require(len(set(budgets)) == len(budgets), 'budgets must be distinct')
    return {'graph': None, **{f'bounded_{b}': b for b in budgets}}


def _select(history, methods):
    """Search the prefix directly, including the current candidate. min retains the first tie."""
    current = history[-1]['updates']
    picks, fallback = {'latest': current}, {'latest': False}
    for name, limit in methods.items():
        eligible = (row for row in history if row['max_extra_steps'] is not None
                    and (limit is None or row['max_extra_steps'] <= limit))
        best = min(eligible, key=lambda row: row['residual'], default=None)
        picks[name] = current if best is None else best['updates']
        fallback[name] = best is None
    return picks, fallback


def _count(cohorts, row, by_update):
    """Include fallback outcomes in all scores. Compare residuals only when both picks qualify."""
    n = len(row['actions'])
    graph = by_update[row['picks']['graph']]
    for method, k in row['picks'].items():
        key = row['layout'], row['alpha'], row['schedule'], method
        if key not in cohorts:
            cohorts[key] = dict(layout=key[0], alpha=key[1], schedule=key[2], method=method,
                                checks=0, perfect=0, all_reached=0, zero_arrivals=0, shortest=0,
                                starts=0, fallback=0, used_older=0, fallback_reached=0, residual_cost=0)
        counts = cohorts[key]
        pick = by_update[k]
        fallback = row['fallback'][method]
        reached = pick['successes'] == n
        counts['checks'] += 1
        counts['perfect'] += pick['shortest'] == n
        counts['all_reached'] += reached
        counts['zero_arrivals'] += pick['successes'] == 0
        counts['shortest'] += pick['shortest']
        counts['starts'] += n
        counts['fallback'] += fallback
        counts['used_older'] += k < row['updates']
        counts['fallback_reached'] += fallback and reached
        counts['residual_cost'] += (method.startswith('bounded_') and not fallback
                                    and pick['residual'] > graph['residual'])


def analyze(directory, budgets=DEFAULT_BUDGETS):
    """Return all checkpoint decisions and main evaluation counts by configuration and rule."""
    methods = _methods(budgets)
    source, _ = verified_records(directory)
    records, cohorts = [], {}
    for trial, keys in itertools.groupby(source, key=lambda key: key[:-1]):
        layout, seed, alpha, schedule = trial
        factor = setup(layout)[-1]
        history, by_update = [], {}
        for key in keys:
            original = source[key]
            k = key[-1]
            scores = diagnostics(layout, original['actions'])
            require(all(original[name] == scores[name] for name in ('successes', 'shortest', 'traps', 'cutoff')),
                    f'route counts differ at {key}')
            row = dict(layout=layout, seed=seed, alpha=alpha, schedule=schedule, updates=k,
                       trace_sha256=original['trace_sha256'], actions=original['actions'],
                       residual=original['residual'], **scores,
                       evaluation=9700 <= seed <= 9711 and k >= 1200 * factor)
            history.append(row)
            by_update[k] = row
            row['picks'], row['fallback'] = _select(history, methods)
            require(row['picks']['graph'] == original['graph_pick'], f'graph pick differs at {key}')
            records.append(row)
            if row['evaluation']:
                _count(cohorts, row, by_update)
    return records, list(cohorts.values())


def paired_budgets(records):
    """Align independent layout runs by seed and scaled training budget.

    Each row measures the outcome of prefix selection, including fallback.
    Retention looks ahead only when scoring, never when choosing a checkpoint.
    """
    seeds = range(9700, 9712)
    budgets = range(600, 2401, 100)
    index = {}
    for row in records:
        if row['seed'] not in seeds:
            continue
        key = row['layout'], row['seed'], row['alpha'], row['schedule'], row['updates']
        require(key not in index, f'duplicate paired checkpoint {key}')
        index[key] = row
    require(len(index) == len(LAYOUTS) * len(seeds) * 4 * len(budgets),
            'incomplete paired checkpoints')

    methods = next(iter(index.values()))['picks']
    result = []
    for alpha, schedule, method, criterion in itertools.product(
            ('0.0', '0.6'), ('constant', 'step'), methods, ('shortest', 'successes')):
        retained = set(seeds)
        series = []
        for base in reversed(budgets):
            passed = {}
            for layout in LAYOUTS:
                updates = base * setup(layout)[-1]
                passed[layout] = set()
                for seed in seeds:
                    key = layout, seed, alpha, schedule, updates
                    require(key in index, f'missing paired checkpoint {key}')
                    pick = index[key]['picks'][method]
                    picked_key = (*key[:-1], pick)
                    require(pick <= updates and picked_key in index, f'invalid paired pick at {key}')
                    chosen = index[picked_key]
                    if chosen[criterion] == len(chosen['actions']):
                        passed[layout].add(seed)
            joint = set.intersection(*passed.values())
            retained.intersection_update(joint)
            counts = {layout: len(group) for layout, group in passed.items()}
            series.append(dict(alpha=alpha, schedule=schedule, method=method, criterion=criterion,
                               base_updates=base, **counts, joint=len(joint), retained=len(retained),
                               joint_seeds=' '.join(map(str, sorted(joint))),
                               retained_seeds=' '.join(map(str, sorted(retained)))))
        result.extend(reversed(series))
    return result


def _flatten(record):
    row = record.copy()
    picks = row.pop('picks')
    fallback = row.pop('fallback')
    row['evaluation'] = int(row['evaluation'])
    for method, update in picks.items():
        row[method + '_pick'] = update
        row[method + '_fallback'] = int(fallback[method])
    return row


def write_report(output, records, cohorts):
    """Publish all CSVs together, leaving existing reports untouched."""
    output = Path(output)
    require(not output.exists(), 'choose a new output directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'report'
        stage.mkdir()
        fields = list(_flatten(records[0]))
        (stage / 'checkpoints.csv').write_bytes(encode(map(_flatten, records), fields))
        (stage / 'cohorts.csv').write_bytes(encode(cohorts, list(cohorts[0])))
        paired = paired_budgets(records)
        (stage / 'paired.csv').write_bytes(encode(paired, list(paired[0])))
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='verified GridWorld transfer archive')
    parser.add_argument('--budgets', type=int, nargs='+', default=DEFAULT_BUDGETS,
                        help='distinct nonnegative limits in steps (default: 0 2 4)')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path, metavar='DIR', help='new directory for checkpoints.csv, cohorts.csv and paired.csv')
    mode.add_argument('--verify', type=Path, metavar='CSV', help='compare with an existing cohorts.csv')
    mode.add_argument('--verify-paired', type=Path, metavar='CSV', help='compare with an existing paired.csv')
    args = parser.parse_args()
    try:
        records, cohorts = analyze(args.archive, args.budgets)
        if args.out:
            write_report(args.out, records, cohorts)
        elif args.verify_paired:
            paired = paired_budgets(records)
            require(args.verify_paired.read_bytes() == encode(paired, list(paired[0])), 'paired budget mismatch')
        else:
            require(args.verify.read_bytes() == encode(cohorts, list(cohorts[0])), 'budget cohort mismatch')
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f'Verified {len(records)} checkpoints, {sum(r["evaluation"] for r in records)} evaluations '
          f'and {len(cohorts)} comparisons')


if __name__ == '__main__':
    main()
