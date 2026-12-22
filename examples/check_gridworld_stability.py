"""Independent standard-library validation of GridWorld stability experiment exports."""
import argparse
from collections import deque
import csv
import itertools
import math
from pathlib import Path
import re
import struct
from statistics import mean

SUMMARY = 'seed alpha schedule updates shortest successes traps cutoff q_mae q_max_error trace_sha256'.split()
POLICY = 'seed alpha schedule updates row col action q_up q_down q_left q_right n_up n_down n_left n_right'.split()
CELLS = [(r, c) for c in range(1, 5) for r in range(1, 5) if (r, c) not in ((2, 2), (4, 4))]
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(text, label):
    require(bool(re.fullmatch(r'0|[1-9][0-9]*', text)), f'{label} must be a nonnegative integer, got {text!r}')
    return int(text)


def number(text, label):
    value = float(text)
    require(math.isfinite(value), f'{label} must be finite')
    return value


def read_csv(path, fields):
    with path.open(newline='') as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames == fields, f'{path.name} has unexpected columns')
        rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows), f'{path.name} has malformed rows')
    return rows


def identity(row):
    require(row['alpha'] in ('0.0', '0.6'), 'alpha must be exactly 0.0 or 0.6')
    require(row['schedule'] in ('constant', 'step'), 'unknown schedule')
    return integer(row['seed'], 'seed'), row['alpha'], row['schedule'], integer(row['updates'], 'updates')


def neighbor(cell, action):
    dr, dc = DIRECTIONS[action-1]
    return max(1, min(4, cell[0]+dr)), max(1, min(4, cell[1]+dc))


def oracle():
    distances = {(4, 4): 0}
    queue = deque(distances)
    while queue:
        cell = queue.popleft()
        for action in range(1, 5):
            other = neighbor(cell, action)
            if other != (2, 2) and other not in distances:
                distances[other] = distances[cell]+1
                queue.append(other)
    def f32(value):
        return struct.unpack('f', struct.pack('f', value))[0]

    gamma, reward = f32(.9), f32(-.02)

    def q(cell, action):
        other = neighbor(cell, action)
        if other == (4, 4):
            return 1.
        if other == (2, 2):
            return -1.
        d = distances[other]
        value = reward*(1-gamma**(d-1))/(1-gamma) + gamma**(d-1)
        return reward+gamma*value
    return distances, {cell: [q(cell, a) for a in range(1, 5)] for cell in CELLS}


def assess(policy):
    distances, reference = oracle()
    counts = dict(shortest=0, successes=0, traps=0, cutoff=0)
    errors = []
    for start in CELLS:
        errors.extend(abs(a-b) for a, b in zip(policy[start]['q'], reference[start]))
        cell = start
        for step in range(1, 17):
            cell = neighbor(cell, policy[cell]['action'])
            if cell == (4, 4):
                counts['successes'] += 1
                counts['shortest'] += step == distances[start]
                break
            if cell == (2, 2):
                counts['traps'] += 1
                break
        else:
            counts['cutoff'] += 1
    return counts, sum(errors)/len(errors), max(errors)


def close(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10),
            f'{label} differs: exported {actual}, independently computed {expected}')


def validate(directory, smoke=False, reference=None):
    seeds = [9601] if smoke else range(9601, 9616)
    updates = (600, 1200) if smoke else (600, 900, 1200, 1800, 2400)
    expected = set(itertools.product(seeds, ('0.0', '0.6'), ('constant', 'step'), updates))
    summaries, policies = {}, {}
    for row in read_csv(directory/'summary.csv', SUMMARY):
        key = identity(row)
        require(key not in summaries, f'duplicate summary {key}')
        require(bool(re.fullmatch('[0-9a-f]{64}', row['trace_sha256'])), f'invalid trace digest {key}')
        summaries[key] = row
    require(set(summaries) == expected, 'summary Cartesian coverage differs from requested seeds, alpha, schedules and checkpoints')
    for row in read_csv(directory/'policy.csv', POLICY):
        key = identity(row)
        cell = integer(row['row'], 'row'), integer(row['col'], 'col')
        require(key in expected and cell in CELLS, f'unexpected policy identifier {key}, {cell}')
        policy = policies.setdefault(key, {})
        require(cell not in policy, f'duplicate policy cell {key}, {cell}')
        q = [number(row[k], k) for k in POLICY[7:11]]
        action = integer(row['action'], 'action')
        require(action == q.index(max(q))+1, f'action must be first argmax at {key}, {cell}')
        policy[cell] = dict(q=q, action=action, draws=[integer(row[k], k) for k in POLICY[11:]])
    require(set(policies) == expected, 'policy checkpoint coverage differs')
    for key, policy in policies.items():
        require(set(policy) == set(CELLS), f'missing policy cells {key}')
        require(sum(sum(p['draws']) for p in policy.values()) == 16*key[3], f'sample draw total differs at {key}')
        counts, mae, maximum = assess(policy)
        row = summaries[key]
        for label, value in counts.items():
            require(integer(row[label], label) == value, f'{label} rollout count differs at {key}')
        close(number(row['q_mae'], 'q_mae'), mae, f'Q mean error {key}')
        close(number(row['q_max_error'], 'q_max_error'), maximum, f'Q max error {key}')
    for seed, alpha in itertools.product(seeds, ('0.0', '0.6')):
        left, right = (seed, alpha, 'constant', 600), (seed, alpha, 'step', 600)
        require(policies[left] == policies[right], f'paired 600-update policy or draws differ for {seed}, {alpha}')
        require(summaries[left]['trace_sha256'] == summaries[right]['trace_sha256'], f'paired prefix trace differs for {seed}, {alpha}')
        for schedule in ('constant', 'step'):
            for lo, hi in zip(updates, updates[1:]):
                a, b = policies[seed, alpha, schedule, lo], policies[seed, alpha, schedule, hi]
                require(all(x <= y for cell in CELLS for x, y in zip(a[cell]['draws'], b[cell]['draws'])),
                        f'cumulative draws decrease for {seed}, {alpha}, {schedule}')
        if alpha == '0.0':
            for k in updates:
                a, b = (policies[seed, alpha, s, k] for s in ('constant', 'step'))
                require(all(a[cell]['draws'] == b[cell]['draws'] for cell in CELLS),
                        f'uniform draw counts differ between schedules at {seed}, {k}')
    if reference:
        with reference.open(newline='') as file:
            refs = list(csv.DictReader(file))
        seen = set()
        for row in refs:
            seed = integer(row['seed'], 'reference seed')
            require(row['updates'] == '1200', 'reference budget must be 1200 updates')
            require(9601 <= seed <= 9603 and row['alpha'] in ('0.0', '0.6'), 'unexpected reference trial')
            key = seed, row['alpha'], 'constant', 1200
            if key not in expected:
                continue
            require(key not in seen, f'duplicate reference {key}')
            seen.add(key)
            actual = summaries[key]
            require(row['trace_sha256'] == actual['trace_sha256'], f'reference trace differs at {key}')
            for label in ('shortest', 'successes', 'traps', 'cutoff'):
                require(integer(row[label], label) == integer(actual[label], label), f'reference {label} differs at {key}')
            for label in ('q_mae', 'q_max_error'):
                close(number(actual[label], label), number(row[label], label), f'reference {label} {key}')
        wanted = {(s, a, 'constant', 1200) for s in seeds if s <= 9603 for a in ('0.0', '0.6')}
        require(seen == wanted, 'reference coverage differs for original seeds 9601–9603')
    return len(summaries), sum(map(len, policies.values()))


def cohort_table(directory):
    """Summarize the three late checkpoints per seed, keeping the two cohorts separate."""
    rows = {identity(r): r for r in read_csv(directory/'summary.csv', SUMMARY)}
    late = (1200, 1800, 2400)
    for seeds in (range(9601, 9604), range(9604, 9616)):
        for alpha, schedule in itertools.product(('0.0', '0.6'), ('constant', 'step')):
            group = [[rows[seed, alpha, schedule, k] for k in late] for seed in seeds]
            totals = [sum(int(r['shortest']) for r in column) for column in zip(*group)]
            stable = sum(all(int(r['shortest']) == len(CELLS) for r in trial) for trial in group)
            yield dict(seeds=f'{seeds[0]}-{seeds[-1]}', alpha=alpha, schedule=schedule,
                       starts=len(seeds)*len(CELLS), shortest_1200=totals[0], shortest_1800=totals[1],
                       shortest_2400=totals[2], perfect_at_all_three=stable, trials=len(seeds),
                       mean_q_mae_1200=mean(float(t[0]['q_mae']) for t in group))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--report', type=Path, help='write per-cohort late checkpoint totals to a new CSV')
    args = parser.parse_args()
    if args.smoke and args.report:
        parser.error('cohort summaries need the full study')
    runs, cells = validate(args.directory, args.smoke, args.reference)
    if args.report:
        rows = list(cohort_table(args.directory))
        with args.report.open('x', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(f'Validated {runs} checkpoints and {cells} policy cells against the independent BFS oracle')
