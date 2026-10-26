"""TRAIN-only, episode-quota-preserving maximin selection. No training or DEV API.

Input is a separately provenance-verified normalized manifest, NOT a certificate
of native CARLA lineage. See docs/CARLA_TRAIN_COVERAGE_PROTOCOL.md.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

VERSION = 'train-coverage-v1'
BASE = '6189dd50ca49aa23f12b913f2a41106d83192d87'
VARIABLES = ('speed', 'cte', 'heading', 'progress', 'curvature', 'desired_steer')
META = ('id', 'split', 'map', 'road', 'source_dataset', 'episode', 'frame',
        'side', 'driver', 'input_sha256', 'image_sha256')
FIELDS = set(META + VARIABLES)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def group(row):
    return tuple(row[k] for k in ('map', 'road', 'source_dataset', 'episode', 'side', 'driver'))


def validate(rows):
    if not rows:
        raise ValueError('empty TRAIN pool')
    ids, inputs, frames = set(), set(), set()
    for row in rows:
        if set(row) != FIELDS:
            raise ValueError('strict schema: missing or unexpected fields (including DEV/error features)')
        if row['split'] != 'train' or row['map'] != 'Town01' or row['road'] not in (13, 20, 22):
            raise ValueError('outside existing TRAIN road allowlist')
        if row['side'] not in ('left', 'right', 'straight') or row['driver'] not in ('teacher', 'learner'):
            raise ValueError('invalid side/driver')
        if any(not isinstance(row[k], str) or not row[k] for k in ('id', 'source_dataset')):
            raise ValueError('missing identity')
        for k in ('episode', 'frame', 'road'):
            if type(row[k]) is not int or row[k] < 0:
                raise ValueError('invalid source identity')
        for k in ('input_sha256', 'image_sha256'):
            h = row[k]
            if not isinstance(h, str) or len(h) != 64 or any(c not in '0123456789abcdef' for c in h):
                raise ValueError('invalid hash')
        for k in VARIABLES:
            if type(row[k]) not in (int, float) or not math.isfinite(row[k]):
                raise ValueError('nonfinite/nonnumeric state')
        key = (row['source_dataset'], row['episode'], row['frame'])
        if row['id'] in ids or row['input_sha256'] in inputs or key in frames:
            raise ValueError('duplicate id/input/source frame; resolve upstream, never silently deduplicate')
        ids.add(row['id']); inputs.add(row['input_sha256']); frames.add(key)


def check_isolation(rows, registry):
    """Independent reject-only check; registry contains identities, never labels.

    Registry completeness/provenance must be established by the native exporter.
    An overlap rejects the ENTIRE experiment; it never filters candidate rows.
    """
    if set(registry) != {'input_hashes', 'image_hashes', 'episodes', 'roads'}:
        raise ValueError('invalid isolation registry')
    for r in rows:
        if (r['input_sha256'] in registry['input_hashes'] or
                r['image_sha256'] in registry['image_hashes'] or
                [r['source_dataset'], r['episode']] in registry['episodes'] or
                [r['map'], r['road']] in registry['roads']):
            raise ValueError('held-out overlap: stop, do not filter/reselect')


def scales(rows):
    # Population standard deviation computed solely from the full legal TRAIN pool.
    result = {}
    for k in VARIABLES:
        mean = math.fsum(r[k] for r in rows) / len(rows)
        sd = math.sqrt(math.fsum((r[k] - mean)**2 for r in rows) / len(rows))
        result[k] = sd if sd else 1.0
    return result


def distance(a, b, scale):
    return sum(((a[k] - b[k]) / scale[k])**2 for k in VARIABLES)


def rank(row):
    return hashlib.sha256((VERSION + ':' + row['id']).encode()).hexdigest(), row['id']


def maximin(rows, count, scale):
    """Deterministic start/ties; O(count * pool * dimensions), O(pool) memory."""
    remaining = sorted(rows, key=rank)
    selected = [remaining.pop(0)]
    nearest = {r['id']: distance(r, selected[0], scale) for r in remaining}
    while len(selected) < count:
        chosen = min(remaining, key=lambda r: (-nearest[r['id']], rank(r)))
        selected.append(chosen); remaining.remove(chosen)
        for r in remaining:
            nearest[r['id']] = min(nearest[r['id']], distance(r, chosen, scale))
    return selected


def coverage(pool, selected, scale):
    # Same-side joint distance; not marginal-bin occupancy or a DEV tolerance claim.
    distances = [math.sqrt(min(distance(r, s, scale) for s in selected
                               if s['side'] == r['side'])) for r in pool]
    ordered = sorted(distances)
    return {'n': len(pool), 'mean_joint_distance': math.fsum(distances)/len(distances),
            'p95_joint_distance': ordered[math.ceil(.95*len(ordered))-1],
            'max_joint_distance': max(distances)}


def describe(rows):
    return {'samples': len(rows), 'sides': dict(Counter(r['side'] for r in rows)),
            'drivers': dict(Counter(r['driver'] for r in rows)),
            'episodes': len({(r['source_dataset'], r['episode']) for r in rows}),
            'groups': [{'key': list(k), 'count': v} for k, v in sorted(Counter(map(group, rows)).items())],
            'ranges': {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in VARIABLES}}


def select_pair(pool, baseline_ids):
    validate(pool)
    by_id = {r['id']: r for r in pool}
    if len(baseline_ids) != len(set(baseline_ids)) or not baseline_ids:
        raise ValueError('baseline must be unique and nonempty')
    if any(i not in by_id for i in baseline_ids):
        raise ValueError('baseline outside TRAIN pool')
    baseline = [by_id[i] for i in baseline_ids]
    quotas = Counter(map(group, baseline))
    groups = defaultdict(list)
    for r in pool:
        groups[group(r)].append(r)
    if set(groups) != set(quotas):
        raise ValueError('new/unrepresented episode requires a separate protocol')
    scale = scales(pool)
    replacements = {g: iter(maximin(groups[g], n, scale)) for g, n in sorted(quotas.items())}
    candidate = [next(replacements[group(r)]) for r in baseline]
    # Slot group order is preserved, so common training batch permutations pair strata.
    reports = {}
    for side in ('left', 'right', 'straight'):
        p = [r for r in pool if r['side'] == side]
        if p:
            reports[side] = {name: coverage(p, arm, scale) for name, arm in
                             [('fixed', baseline), ('coverage', candidate)]}
    return {'version': VERSION, 'base_sha': BASE, 'pool_sha256': digest(sorted(pool, key=lambda r:r['id'])),
            'baseline_ids': baseline_ids, 'candidate_ids': [r['id'] for r in candidate],
            'scales': scale, 'pool': describe(pool), 'fixed': describe(baseline),
            'coverage': describe(candidate), 'train_joint_coverage': reports,
            'unselected_before': [r['id'] for r in pool if r['id'] not in set(baseline_ids)],
            'added': [r['id'] for r in candidate if r['id'] not in set(baseline_ids)],
            'removed': [r['id'] for r in baseline if r['id'] not in {s['id'] for s in candidate}],
            'training_executed': False, 'closed_loop_executed': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--baseline-ids', type=Path, required=True)
    p.add_argument('--isolation-registry', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('output exists; no overwrite or implicit retry')
    rows = json.loads(args.train.read_text())
    ids = json.loads(args.baseline_ids.read_text())
    registry = json.loads(args.isolation_registry.read_text())
    validate(rows); check_isolation(rows, registry)
    if len(ids) != 512:
        raise ValueError('production experiment requires exactly 512 baseline slots')
    start = time.perf_counter()
    result = select_pair(rows, ids)
    if result['fixed']['sides'] != {'left':192, 'right':192, 'straight':128} or result['fixed']['drivers'] != {'teacher':448, 'learner':64} or result['fixed']['episodes'] != 16:
        raise ValueError('baseline does not match historical audit')
    result['selection_seconds'] = time.perf_counter()-start
    result['isolation_registry_sha256'] = digest(registry)
    result['selector_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False); f.write('\n')


if __name__ == '__main__':
    main()
