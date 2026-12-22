"""Prefix-only Bellman residual checkpoint selection on the fixed 8x9 gate study."""
import argparse
import csv
from functools import lru_cache
import gzip
import io
import math
from pathlib import Path
import re
import struct

from check_gridworld_refresh import COHORTS, validate, load
from check_gridworld_scale import neighbor, rollout, setup
from check_gridworld_stability import integer, number, require

SEEDS = COHORTS['selection']
CHECKPOINTS = range(4500,9001,20)
EVALUATION = range(5240,9001,20)
LAYOUT = '8x9-gate'
CELLS = setup(LAYOUT)[3]
FIELDS = 'seed updates actions trace_sha256 residual selected_update'.split()
REPORT = 'seed method checkpoints perfect zero_arrivals shortest starts final_shortest selected_final'.split()
GUARD_FIELDS = FIELDS + ['violations', 'guard_update']


@lru_cache(None)
def transitions(layout):
    """Cell indices for all actions. -1 is the goal and -2 is the trap."""
    h, w, trap, cells, _ = setup(layout)
    index = {cell: i for i, cell in enumerate(cells)}
    index[h,w] = -1
    index[trap] = -2
    return tuple(index[neighbor(cell,a,h,w)] for cell in cells for a in range(1,5))


def _values(q, edges):
    require(len(q)==len(edges) and all(math.isfinite(v) for v in q),
            'expected finite Q values for every action')
    return [max(q[i:i+4]) for i in range(0,len(q),4)]


def bellman_residual(q, layout=LAYOUT):
    """Max one-step optimality residual over the complete transition table."""
    edges = transitions(layout)
    gamma, step = struct.unpack('ff',struct.pack('ff',.9,-.02))
    values = _values(q, edges)
    residual = 0.
    for value, other in zip(q, edges):
        target = 1. if other==-1 else -1. if other==-2 else step+gamma*values[other]
        residual = max(residual,abs(target-value))
    return residual


def violations(q, layout=LAYOUT):
    """Count greedy edges to a trap or a nonterminal state of no higher value."""
    edges = transitions(layout)
    values = _values(q, edges)
    bad = 0
    for i, value in enumerate(values):
        action = max(range(4), key=lambda a: q[4*i+a])
        other = edges[4*i+action]
        if other == -2 or (other >= 0 and values[other] <= value):
            bad += 1
    return bad


def build(directory, guard=False):
    cohort = 'guard' if guard else 'selection'
    validate(directory,details=True,selection=cohort)
    trials = load(directory,selection=cohort)
    rows = []
    with (directory/'q.f32').open('rb') as file:
        for (seed,arm), checkpoints in trials.items():
            require(seed in COHORTS[cohort] and arm=='per','unexpected selection trial')
            best = None
            eligible = None
            for row in checkpoints:
                raw = file.read(1120)
                require(len(raw)==1120,'truncated Q detail')
                q = struct.unpack('<280f',raw)
                actions = ''.join(str(max(range(4),key=lambda a:q[i+a])+1) for i in range(0,280,4))
                require(actions==row['actions'],'Q actions differ from validated summary')
                residual = bellman_residual(q)
                update = int(row['updates'])
                if best is None or residual<best[0]:
                    best = residual,update
                rows.append(dict(seed=seed,updates=update,actions=actions,trace_sha256=row['trace_sha256'],
                                 residual=residual,selected_update=best[1]))
                if guard:
                    bad = violations(q)
                    if not bad and (eligible is None or residual < eligible[0]):
                        eligible = residual,update
                    rows[-1].update(violations=bad,guard_update=eligible[1] if eligible else update)
        require(not file.read(1),'trailing Q detail')
    rows.sort(key=lambda row:(row['seed'],row['updates']))
    assess(rows,guard)
    return rows


def assess(rows,guard=False):
    """Validate the entire archive, then replay each control without Q labels."""
    seeds = COHORTS['guard'] if guard else SEEDS
    expected = [(seed,k) for seed in seeds for k in CHECKPOINTS]
    actual = [(integer(str(r['seed']),'seed'),integer(str(r['updates']),'updates')) for r in rows]
    require(actual==expected,'selection archive coverage or canonical order differs')
    policies, best, chosen = {}, {}, {}
    counts, eligible, guarded, covered = {}, {}, {}, {}
    for row,(seed,k) in zip(rows,actual):
        require(bool(re.fullmatch('[a-f0-9]{64}',row['trace_sha256'])),'invalid trace digest')
        residual = number(str(row['residual']),'residual')
        require(residual>=0,'negative Bellman residual')
        if seed not in best or residual<best[seed][0]:
            best[seed] = residual,k
        selected = integer(str(row['selected_update']),'selected_update')
        require(selected==best[seed][1],f'prefix minimum or earliest tie differs at {seed}/{k}')
        chosen[seed,k] = selected
        policies[seed,k] = rollout(LAYOUT,row['actions'])
        if guard:
            bad = integer(str(row['violations']), 'violations')
            require(bad<=70, 'invalid violation count')
            if not bad:
                require(policies[seed,k]['successes']==70, 'strict ascent failed to reach the goal')
                if seed not in eligible or residual < eligible[seed][0]:
                    eligible[seed] = residual,k
            guarded[seed,k] = eligible.get(seed,(None,k))[1]
            covered[seed,k] = seed in eligible
            require(integer(str(row['guard_update']),'guard_update')==guarded[seed,k], 'guard prefix differs')
    for seed in seeds:
        methods = {'per':list(EVALUATION), 'frozen':[4500]*len(EVALUATION),
                   'residual':[chosen[seed,k] for k in EVALUATION]}
        if guard:
            methods['guard'] = [guarded[seed,k] for k in EVALUATION]
        for method,selected in methods.items():
            evaluations = [policies[seed,k] for k in selected]
            counts[seed,method] = dict(seed=seed,method=method,checkpoints=len(evaluations),
                perfect=sum(r['shortest']==70 for r in evaluations),
                zero_arrivals=sum(r['successes']==0 for r in evaluations),
                shortest=sum(r['shortest'] for r in evaluations),starts=70*len(evaluations),
                final_shortest=evaluations[-1]['shortest'],selected_final=selected[-1])
            if guard:
                counts[seed,method]['fallback'] = (sum(not covered[seed,k] for k in EVALUATION)
                                                  if method=='guard' else 0)
    return list(counts.values())


def csv_bytes(rows,fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def archive_bytes(rows,guard=False):
    out = io.BytesIO()
    with gzip.GzipFile(filename='',mode='wb',fileobj=out,mtime=0) as file:
        file.write(csv_bytes(rows,GUARD_FIELDS if guard else FIELDS))
    return out.getvalue()


def read_archive(path,guard=False):
    with gzip.open(path,'rt',newline='') as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames==(GUARD_FIELDS if guard else FIELDS),'unexpected selection archive columns')
        rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows),'malformed archive row')
    return rows


def verify(path,report=None,guard=False):
    rows = read_archive(path,guard)
    counts = assess(rows,guard)
    if report is not None:
        require(report.read_bytes()==csv_bytes(counts,list(counts[0])),'selection report differs from archive')
    return counts


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--build',type=Path,metavar='DIR')
    mode.add_argument('--verify',type=Path,metavar='ARCHIVE')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--guard',action='store_true',help='separate strict-ascent study on seeds 9676–9699')
    parser.add_argument('--report',type=Path,required=True)
    args = parser.parse_args()
    if args.build:
        if args.out is None:
            parser.error('--build needs --out')
        rows = build(args.build,args.guard)
        content = archive_bytes(rows,args.guard)
        counts = assess(rows,args.guard)
        report = csv_bytes(counts,list(counts[0]))
        # An existing artifact can be checked by regeneration without replacement.
        for path,data in ((args.out,content),(args.report,report)):
            if path.exists():
                require(path.read_bytes()==data,f'regenerated artifact differs from {path}')
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as file:
                    file.write(data)
    else:
        if args.out is not None:
            parser.error('--out requires --build')
        verify(args.verify,args.report,args.guard)
    print('Validated checkpoint selection for 24 seeds and 189 evaluation points per seed')
