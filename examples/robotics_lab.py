"""Build a self-contained comparison of three archived locomotion experiments."""

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_suffix('.html')
MODES = ('raw', 'heading', 'tracked')
POLICIES = ('teachers', 'holosoma', 'original')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def turns(report, commands):
    """The paths are display samples. Error metrics use the full 50 Hz runs."""
    require(report['segments'] == commands, 'different velocity schedule')
    ticks = sum(s['ticks'] for s in commands)
    reference = report['reference_path']
    require(len(commands) == 2 and all(
        s['ticks'] == 1000 and s['command'] == [0.5, 0, sign*math.pi/10]
        for s, sign in zip(commands, (1, -1))), 'expected the two 20 s turns')
    require(report['sample_seconds'] == [n/2 for n in range(81)], 'invalid sample times')

    def check_path(points):
        require((len(points)-1)*25 == ticks and
                all(len(p) == 2 and all(math.isfinite(v) for v in p) for p in points),
                'expected complete 2 Hz planar paths')

    check_path(reference)
    # Independent analytic coordinates of the two circular arcs.
    for t, point in zip(report['sample_seconds'], reference):
        angle, radius = math.pi*t/10, 5/math.pi
        target = (radius*math.sin(angle), (1 if t <= 20 else -1)*radius*(1-math.cos(angle)))
        require(math.dist(point, target) < 1e-7, 'reference does not follow the commands')
    models = {}
    for robot in report['robots']:
        name = robot['robot']
        require(name not in models, 'duplicate robot')
        models[name] = {}
        for mode, gains in zip(MODES, ((0, 0), (1, 0), (1, 1))):
            run = robot[mode]
            require((run['heading_gain'], run['position_gain']) == gains and not run['lookahead'],
                    'mislabeled feedback mode')
            check_path(run['path'])
            require(run['ticks'] == ticks+1 and run['robot'] == name, 'inconsistent rollout')
            require(max(map(math.dist, reference, run['path'])) <= run['max_position_error']+1e-7
                    and math.isclose(math.dist(reference[-1], run['path'][-1]),
                                     run['end_position_error'], abs_tol=1e-7)
                    and 0 <= run['position_rmse'] <= run['max_position_error'],
                    'inconsistent tracking error')
            models[name][mode] = {k: run[k] for k in
                                  ('path', 'position_rmse', 'max_position_error', 'end_position_error')}
    require(models.keys() == {'g1', 'h1', 'h1_2'}, 'incomplete robot comparison')
    return dict(reference=reference, models=models)


def check_walk(row, rules, schedule):
    """Recompute the pass flag from the measured segments, including early falls."""
    walks, segments, fall = row['walks'], row['segments'], row['fall']
    require(len(walks) == 2 and all(schedule['min_walk'] <= w <= schedule['max_walk'] for w in walks),
            'invalid walk durations')
    end = schedule['stand'] + sum(walks) + 2*schedule['stop']
    require(row['steps'] == (end if fall is None else fall) and 0 < row['steps'] <= end,
            'inconsistent walk length')
    count = sum(row['steps'] > start for start in
                (schedule['stand'], schedule['stand'] + walks[0] + schedule['stop']))
    require(len(segments) == count, 'missing walk segment')
    for i, segment in enumerate(segments):
        passed = ((fall is None or i+1 < count)
                  and segment['forward'] >= rules['min_forward']*walks[i]/250
                  and segment['left']+segment['right'] >= math.ceil(rules['min_steps']*walks[i]/250)
                  and segment['stop_drift'] <= rules['max_stand_drift']
                  and segment['end_speed'] <= rules['max_end_speed'])
        require(segment['duration'] == walks[i] and segment['passed'] == passed,
                'inconsistent segment outcome')
    passed = (fall is None and row['warmup_drift'] <= rules['max_stand_drift']
              and row['max_lateral'] <= rules['max_lateral'] and all(s['passed'] for s in segments))
    require(row['passed'] == passed, 'inconsistent restart outcome')


def restarts(base, held):
    """Pair by starting clip and perturbation, independent of storage order."""
    for field in ('policy_sha256', 'seeds', 'perturbations', 'rules', 'schedule', 'tracking'):
        require(base[field] == held[field], f'different restart conditions: {field}')
    require(base['seeds'] == 21 and base['dwell'] == 0 and held['dwell'] == 65, 'wrong timing study')
    require(base['schedule']['stop'] == 100 and base['tracking'] == {'period': 25, 'braking': 35},
            'unexpected braking schedule')

    def index(report):
        rows = report['rows']
        entries = {(r['name'], r['seed']): r for r in rows}
        names = {r['name'] for r in rows}
        require(len(names) == 6 and len(entries) == len(rows) and
                entries.keys() == {(n, s) for n in names for s in range(1, 22)},
                'duplicate or missing restart')
        require(sum(r['passed'] for r in rows) == report['stats']['passed'] and
                sum(r['fall'] is not None for r in rows) == report['stats']['falls'],
                'inconsistent restart totals')
        return entries

    a, b = index(base), index(held)
    require(a.keys() == b.keys(), 'different clips')
    pairs = []
    for name, seed in sorted(a):
        x, y = a[name, seed], b[name, seed]
        require(x['walks'] == y['walks'] and x['segments'][:1] == y['segments'][:1],
                'unmatched first walk')
        for row in (x, y):
            check_walk(row, base['rules'], base['schedule'])
        require(y['delayed'] == ((-x['walks'][0]) % 25 if len(y['segments']) == 2 else 0),
                'inconsistent restart delay')
        if seed == 1:  # Unperturbed resets are not part of either cohort.
            continue
        pairs.append(dict(clip=name, seed=seed, walks=x['walks'], delayed=y['delayed'],
                          passed=[x['passed'], y['passed']], falls=[x['fall'], y['fall']]))
    return pairs


def crossings(reports, direction, starts=None):
    """Recompute crossing successes and match the three policies on each terrain."""
    if starts is None:
        starts = {}
    results = {}
    for policy in POLICIES:
        report = reports[policy]
        require(report['model'] == policy and report['trials'] == len(report['rows']) == 4,
                'wrong crossing group')
        trials = {}
        for row in report['rows']:
            seed = row['seed']
            require(type(seed) is int and seed not in trials and row['kind'] == 'stepping_stones_columns'
                    and row['clip_start'] == row['yaw_rate'] == 0 and row['stand'] == 1
                    and math.isclose(direction*row['vx'], 0.8, abs_tol=1e-6),
                    'duplicate trial or wrong crossing command')
            key = (report['difficulty'], row['terrain_sha256'], row['state_sha256'],
                   row['clip_sha256'], row['clip_start'], abs(row['vx']), row['yaw_rate'], row['stand'])
            require(starts.setdefault(seed, key) == key, 'unmatched starting conditions')
            loads = row['crossing']['neighbor_samples']
            distance = direction*row['crossing']['end_x']
            fall = row['reason'] in ('low_height', 'gravity')
            require(math.isfinite(distance) and 1 <= row['step'] <= 500
                    and (fall or (row['reason'] == 'timeout' and row['step'] == 500))
                    and len(loads) == 2 and all(type(n) is int and 0 <= n <= row['step'] for n in loads),
                    'invalid crossing outcome')
            trials[seed] = dict(seed=seed, distance=distance, loads=loads, fall=fall,
                                passed=not fall and distance > 5.2 and min(loads) > 0)
        require(sum(t['passed'] for t in trials.values()) == report['total']['crossed'] and
                sum(t['fall'] for t in trials.values()) == report['total']['falls'],
                'inconsistent crossing totals')
        results[policy] = [trials[s] for s in sorted(trials)]
    require(starts and all(len(r) == len(starts) for r in results.values()), 'missing crossing pair')
    return results


def collect(root=ROOT):
    sources = {}

    def load(path):
        raw = (root/path).read_bytes()
        sources[path] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    balance = 'supervisualmimic/results/balance/'
    stones = 'rpl/results/stones/crossing/'
    # Both directions must reuse the four starting states and maps.
    starts = {}
    return dict(turns=turns(load('unitree/results/turns.json'), load('unitree/examples/turns.json')),
                restarts=restarts(load(balance+'restart-timing.json'), load(balance+'settled-timing.json')),
                crossings={name: crossings({p: load(f'{stones}{p}-{name}.json') for p in POLICIES}, sign, starts)
                           for name, sign in (('forward', 1), ('backward', -1))},
                sources=sources)


def render(data):
    payload = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    template = TEMPLATE.read_text(encoding='utf-8')
    require(template.count('<!--DATA-->') == 1, 'missing or ambiguous data slot')
    return template.replace('<!--DATA-->', payload)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new HTML file')
    destination = parser.parse_args().output
    page = render(collect())
    with destination.open('x', encoding='utf-8') as stream:
        stream.write(page)
    print(destination)
