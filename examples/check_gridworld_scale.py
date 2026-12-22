"""Independent BFS and export consistency checks for the rectangular GridWorld study."""
import argparse
from collections import deque
import csv
from functools import lru_cache
import itertools
from pathlib import Path
import re
from statistics import mean
import struct
from tempfile import TemporaryDirectory

from check_gridworld_stability import close, integer, number, read_csv, require

SUMMARY = 'layout seed alpha schedule updates shortest successes traps cutoff q_mae q_max_error trace_sha256 actions'.split()
POLICY = 'layout seed alpha schedule updates row col action q_up q_down q_left q_right n_up n_down n_left n_right'.split()
COUNTS = ('shortest', 'successes', 'traps', 'cutoff')
BASE = (600, 900, 1200, 1800, 2400)
LAYOUTS = {f'{h}x{w}-{kind}': (h, w, ((h+1)//2, (w+1)//2) if kind=='center' else (h-1, w))
           for h, w in ((4, 4), (5, 6), (8, 9)) for kind in ('center', 'gate')}
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@lru_cache(None)
def setup(layout):
    h, w, trap = LAYOUTS[layout]
    cells = [(r, c) for c in range(1, w+1) for r in range(1, h+1) if (r, c) not in (trap, (h, w))]
    factor = len(cells)//14
    return h, w, trap, cells, factor


def neighbor(cell, action, h, w):
    dr, dc = DIRECTIONS[action-1]
    return max(1, min(h, cell[0]+dr)), max(1, min(w, cell[1]+dc))


@lru_cache(None)
def oracle(layout):
    h, w, trap, cells, _ = setup(layout)
    goal = h, w
    distances = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for a in range(1, 5):
            other = neighbor(cell, a, h, w)
            if other != trap and other not in distances:
                distances[other] = distances[cell]+1
                queue.append(other)
    def f32(value):
        return struct.unpack('f', struct.pack('f', value))[0]

    gamma, reward = f32(.9), f32(-.02)

    def q(cell, action):
        other = neighbor(cell, action, h, w)
        if other == goal:
            return 1.
        if other == trap:
            return -1.
        d = distances[other]
        return reward+gamma*(reward*(1-gamma**(d-1))/(1-gamma)+gamma**(d-1))
    return distances, {cell: [q(cell, a) for a in range(1, 5)] for cell in cells}


def rollout(layout, actions):
    h, w, trap, cells, _ = setup(layout)
    dist, _ = oracle(layout)
    require(len(actions) == len(cells) and all(a in '1234' for a in actions), f'invalid actions for {layout}')
    policy = dict(zip(cells, map(int, actions)))
    counts = dict.fromkeys(COUNTS, 0)
    for start in cells:
        cell = start
        for k in range(1, h*w+1):
            cell = neighbor(cell, policy[cell], h, w)
            if cell == (h, w):
                counts['successes'] += 1
                counts['shortest'] += k == dist[start]
                break
            if cell == trap:
                counts['traps'] += 1
                break
        else:
            counts['cutoff'] += 1
    return counts


def identity(row):
    require(row['layout'] in LAYOUTS, 'unknown layout')
    require(row['alpha'] in ('0.0', '0.6'), 'unknown alpha')
    require(row['schedule'] in ('constant', 'step', 'scaled'), 'unknown schedule')
    return row['layout'], integer(row['seed'], 'seed'), row['alpha'], row['schedule'], integer(row['updates'], 'updates')


def coverage():
    keys = set()
    for layout in LAYOUTS:
        factor = setup(layout)[-1]
        checkpoints = sorted(set(BASE) | {k*factor for k in BASE})
        seeds = list(range(9616, 9628)) + ([9602] if layout=='4x4-center' else [])
        schedules = ('constant', 'step', 'scaled') if factor > 1 else ('constant', 'step')
        keys.update(itertools.product([layout], seeds, ('0.0', '0.6'), schedules, checkpoints))
    return keys


def validate(directory, details=False, reference=None):
    expected, summaries = coverage(), {}
    for row in read_csv(directory/'summary.csv', SUMMARY):
        key = identity(row)
        require(key not in summaries, f'duplicate summary {key}')
        require(key in expected, f'unexpected summary identifier {key}')
        require(bool(re.fullmatch('[0-9a-f]{64}', row['trace_sha256'])), f'invalid trace hash {key}')
        for label, value in rollout(key[0], row['actions']).items():
            require(integer(row[label], label) == value, f'{label} rollout differs at {key}')
        mae, maximum = (number(row[k], k) for k in ('q_mae', 'q_max_error'))
        require(0 <= mae <= maximum, f'invalid Q error bounds at {key}')
        summaries[key] = row
    require(set(summaries) == expected, 'summary Cartesian coverage differs')
    policies = {}
    if details:
        for row in read_csv(directory/'policy.csv', POLICY):
            key = identity(row)
            require(key in expected, f'unexpected policy identifier {key}')
            cell = integer(row['row'], 'row'), integer(row['col'], 'col')
            require(cell in setup(key[0])[3], f'unexpected cell {key}, {cell}')
            policy = policies.setdefault(key, {})
            require(cell not in policy, f'duplicate policy cell {key}, {cell}')
            q = [number(row[k], k) for k in POLICY[8:12]]
            action = integer(row['action'], 'action')
            require(action == q.index(max(q))+1, f'action must be first argmax at {key}, {cell}')
            policy[cell] = (action, q, [integer(row[k], k) for k in POLICY[12:]])
        require(set(policies) == expected, 'policy checkpoint coverage differs')
        references = {layout: oracle(layout)[1] for layout in LAYOUTS}
        for key, policy in policies.items():
            cells = setup(key[0])[3]
            require(set(policy) == set(cells), f'missing policy cells {key}')
            require(''.join(str(policy[c][0]) for c in cells) == summaries[key]['actions'], f'actions disagree at {key}')
            require(sum(sum(p[2]) for p in policy.values()) == 16*key[-1], f'draw total differs at {key}')
            errors = [abs(a-b) for c in cells for a, b in zip(policy[c][1], references[key[0]][c])]
            close(float(summaries[key]['q_mae']), sum(errors)/len(errors), f'Q mean error {key}')
            close(float(summaries[key]['q_max_error']), max(errors), f'Q max error {key}')
    groups = {}
    for key in expected:
        groups.setdefault((key[0], key[1], key[2], key[4]), []).append(key)
    for (layout, seed, alpha, update), keys in groups.items():
        factor = setup(layout)[-1]
        for a, b in itertools.combinations(keys, 2):
            threshold = min(600*(factor if k[3]=='scaled' else 1) for k in (a, b) if k[3]!='constant')
            if update <= threshold:
                fields = (*COUNTS, 'q_mae', 'q_max_error', 'trace_sha256', 'actions')
                require(all(summaries[a][f] == summaries[b][f] for f in fields), f'paired prefix differs at {a}, {b}')
                if details:
                    require(policies[a] == policies[b], f'paired policy or draws differ at {a}, {b}')
            if details and alpha=='0.0':
                require(all(policies[a][c][2] == policies[b][c][2] for c in policies[a]), f'uniform draws differ at {a}, {b}')
    if details:
        trials = {}
        for key in expected:
            trials.setdefault(key[:-1], []).append(key)
        for keys in trials.values():
            keys.sort(key=lambda k: k[-1])
            for a, b in zip(keys, keys[1:]):
                require(all(x <= y for c in policies[a] for x, y in zip(policies[a][c][2], policies[b][c][2])),
                        f'cumulative draws decrease at {b}')
    if reference:
        fields = 'seed alpha schedule updates shortest successes traps cutoff q_mae q_max_error trace_sha256'.split()
        matched = set()
        for row in read_csv(reference, fields):
            if row['seed'] != '9602':
                continue
            key = ('4x4-center', 9602, row['alpha'], row['schedule'], integer(row['updates'], 'reference updates'))
            require(key in expected and key not in matched, f'unexpected or duplicate reference {key}')
            matched.add(key)
            for field in (*COUNTS, 'trace_sha256'):
                require(row[field] == summaries[key][field], f'reference {field} differs at {key}')
            for field in ('q_mae', 'q_max_error'):
                close(number(row[field], field), float(summaries[key][field]), f'reference {field} {key}')
        require(matched == {k for k in expected if k[1]==9602}, 'reference seed 9602 coverage differs')
    return len(summaries), sum(map(len, policies.values()))


def merge(parts, directory, reference=None):
    """Join disjoint training shards, publishing only after full validation."""
    require(not directory.exists(), 'choose a new output directory')
    directory.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory.parent) as name:
        stage = Path(name)/'study'
        stage.mkdir()
        for file, columns in [('summary.csv', SUMMARY), ('policy.csv', POLICY)]:
            with (stage/file).open('w', newline='') as out:
                writer = csv.DictWriter(out, fieldnames=columns, lineterminator='\n')
                writer.writeheader()
                for part in sorted(parts):
                    writer.writerows(read_csv(part/file, columns))
        result = validate(stage, details=True, reference=reference)
        stage.rename(directory)
        return result


def cohort_table(directory):
    """Compare budgets and schedules within each layout, excluding the historical control."""
    rows = {identity(row): row for row in read_csv(directory/'summary.csv', SUMMARY)}
    seeds = range(9616, 9628)
    for layout, alpha in itertools.product(LAYOUTS, ('0.0', '0.6')):
        _, _, _, cells, factor = setup(layout)
        n = len(cells)
        schedules = ('constant', 'step', 'scaled') if factor > 1 else ('constant', 'step')
        for basis, multiple in [('updates', 1), ('draws', factor)]:
            for schedule in schedules:
                for base in BASE:
                    k = base * multiple
                    observed = [rows[layout, seed, alpha, schedule, k] for seed in seeds]
                    shortest = [int(row['shortest']) for row in observed]
                    delta = [value - int(rows[layout, seed, alpha, 'constant', k]['shortest'])
                             for seed, value in zip(seeds, shortest)]
                    yield dict(layout=layout, alpha=alpha, basis=basis, base=base, updates=k,
                               schedule=schedule, seeds=len(seeds), starts=n*len(seeds),
                               shortest=sum(shortest), perfect=shortest.count(n),
                               reached=sum(int(r['successes']) for r in observed),
                               traps=sum(int(r['traps']) for r in observed),
                               cutoff=sum(int(r['cutoff']) for r in observed),
                               improved=sum(x > 0 for x in delta), tied=delta.count(0),
                               worse=sum(x < 0 for x in delta),
                               mean_q_mae=mean(float(r['q_mae']) for r in observed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--details', action='store_true')
    parser.add_argument('--merge', type=Path, nargs='+', metavar='PART',
                        help='join and verify complete shards, including policy.csv, in a fresh directory')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--report', type=Path, help='write a new per-layout comparison CSV')
    args = parser.parse_args()
    if args.merge:
        checkpoints, cells = merge(args.merge, args.directory, args.reference)
    else:
        checkpoints, cells = validate(args.directory, args.details, args.reference)
    if args.report:
        rows = list(cohort_table(args.directory))
        with args.report.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(f'Validated {checkpoints} checkpoints and {cells} detailed policy cells')
