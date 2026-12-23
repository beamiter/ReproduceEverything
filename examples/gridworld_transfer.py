"""Choose checkpoints from past Q tables only, then score the resulting greedy policies."""
import argparse
import csv
import gzip
import io
import itertools
import math
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

from check_gridworld_scale import LAYOUTS, POLICY, SUMMARY, identity, rollout, setup
from check_gridworld_stability import require
from check_gridworld_transfer import coverage, rows, validate
from checkpoint_selection import bellman_residual, transitions, violations

METHODS = {'latest':'updates', 'frozen':'frozen', 'residual':'residual_pick',
           'ascent':'ascent_pick', 'graph':'graph_pick'}
FIELDS = ('layout seed alpha schedule updates shortest successes traps cutoff trace_sha256 actions '
          'residual violations cycle_safe frozen residual_pick ascent_pick graph_pick').split()


def cycle_safe(layout, actions):
    """Every greedy path must end at the goal. Each nonterminal edge is followed at most once."""
    edges = transitions(layout)
    require(len(actions)*4 == len(edges) and all(a in '1234' for a in actions), 'invalid greedy actions')
    solved = {-1}  # goal
    for start in range(len(actions)):
        current = start
        path = set()
        while current not in solved:
            if current == -2 or current in path:
                return False
            path.add(current)
            current = edges[4*current + int(actions[current])-1]
        solved.update(path)
    return True


class Prefix:
    """Online selectors for one training run. No reference values or rollout labels are inputs."""
    def __init__(self):
        self.first = self.last = None
        self.best = {}

    def choose(self, k, residual, ascent_ok, graph_ok):
        require(k > 0 and (self.last is None or k > self.last), 'updates must be increasing')
        require(math.isfinite(residual) and residual >= 0, 'invalid residual')
        require(not ascent_ok or graph_ok, 'ascent-qualified policy cannot contain a cycle or trap')
        self.last = k
        if self.first is None:
            self.first = k
        chosen = {'frozen':self.first}
        for method, ok in [('residual',True), ('ascent',ascent_ok), ('graph',graph_ok)]:
            if ok and (method not in self.best or residual < self.best[method][0]):
                self.best[method] = residual, k
            chosen[METHODS[method]] = self.best[method][1] if method in self.best else k
        return chosen


def derive(key, q, digest, prefix):
    layout, seed, alpha, schedule, k = key
    residual = bellman_residual(q,layout)
    bad = violations(q,layout)
    actions = ''.join(str(max(range(4),key=lambda a:q[i+a])+1) for i in range(0,len(q),4))
    safe = cycle_safe(layout, actions)
    choices = prefix.choose(k,residual,bad==0,safe)
    # The independent environment and shortest-path oracle are used only for scoring.
    totals = rollout(layout,actions)
    require(safe == (totals['successes'] == len(actions)), 'policy graph disagrees with rollout')
    return dict(layout=layout,seed=seed,alpha=alpha,schedule=schedule,updates=k,
                **totals,trace_sha256=digest,actions=actions,residual=residual,
                violations=bad,cycle_safe=int(safe),**choices)


def report(records):
    """One comparison per map, replay distribution, training schedule and selection rule."""
    totals = []
    for layout, alpha, schedule in itertools.product(LAYOUTS, ('0.0','0.6'), ('constant','step')):
        _,_,_,cells,factor = setup(layout)
        n = len(cells)
        for method, field in METHODS.items():
            counts = dict(checks=0,perfect=0,all_reached=0,zero_arrivals=0,shortest=0,starts=0,
                          fallback=0,used_older=0,improved=0,tied=0,worse=0)
            for seed in range(9700,9712):
                diff = 0
                for base in range(1200,2401,100):
                    trial = (layout,seed,alpha,schedule)
                    latest = records[(*trial,base*factor)]
                    pick = records[(*trial,latest[field])]
                    counts['checks'] += 1
                    counts['perfect'] += pick['shortest']==n
                    counts['all_reached'] += pick['successes']==n
                    counts['zero_arrivals'] += pick['successes']==0
                    counts['shortest'] += pick['shortest']
                    counts['starts'] += n
                    counts['used_older'] += pick['updates']<latest['updates']
                    # An eligible pick may legitimately be the newest one.
                    counts['fallback'] += ((method=='graph' and not pick['cycle_safe']) or
                                           (method=='ascent' and pick['violations']>0))
                    diff += (pick['shortest']==n) - (latest['shortest']==n)
                counts['improved' if diff>0 else 'worse' if diff<0 else 'tied'] += 1
            totals.append(dict(layout=layout,alpha=alpha,schedule=schedule,method=method,**counts))
    return totals


def encode(records, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode('utf-8')


def verified_records(directory, reference=None):
    """Return the records derived from the checked Q tables and their validated totals."""
    directory = Path(directory)
    with gzip.open(directory/'records.csv.gz','rt',newline='') as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames==FIELDS,'invalid archive columns')
        saved = list(reader)
    keys = sorted(coverage())
    require(len(saved)==len(keys),'incomplete checkpoint archive')
    records = {}
    stream = iter(saved)
    for layout, group in itertools.groupby(keys,key=lambda key:key[0]):
        fmt = struct.Struct('<' + str(len(transitions(layout)))+'f')
        with gzip.open(directory/(layout+'.f32.gz'),'rb') as file:
            for trial, checkpoints in itertools.groupby(group,key=lambda key:key[:-1]):
                prefix = Prefix()
                for key in checkpoints:
                    row = next(stream)
                    require(identity(row)==key and None not in row and None not in row.values(),
                            f'unexpected record order or fields at {key}')
                    require(re.fullmatch('[0-9a-f]{64}',row['trace_sha256']),f'invalid digest at {key}')
                    block = file.read(fmt.size)
                    require(len(block)==fmt.size,f'truncated values at {key}')
                    actual = derive(key,fmt.unpack(block),row['trace_sha256'],prefix)
                    require(all(str(actual[k])==row[k] for k in FIELDS),f'checkpoint or selection differs at {key}')
                    records[key] = actual
            require(not file.read(1),f'unexpected trailing Q values for {layout}')
    if reference:
        verify_controls(records,reference)
    totals = report(records)
    require((directory/'cohorts.csv').read_bytes()==encode(totals,list(totals[0])), 'aggregate mismatch')
    return records, totals


def verify(directory, reference=None):
    return verified_records(directory, reference)[1]


def verify_controls(records, reference):
    """The old study had a denser grid. Check only snapshots shared by the two studies."""
    matched = set()
    with gzip.open(reference,'rt',newline='') as file:
        for row in csv.DictReader(file):
            seed, k = int(row['seed']),int(row['updates'])
            if seed not in (9679,9692) or k not in range(4500,9001,500):
                continue
            actual = records['8x9-gate',seed,'0.6','step',k]
            require((seed,k) not in matched and all(str(actual[f])==row[f] for f in
                    ('trace_sha256','actions','residual','violations')),f'control mismatch at {seed}/{k}')
            matched.add((seed,k))
    require(len(matched)==20,'missing historical control')


def build(directory, output, reference=None):
    directory, output = Path(directory), Path(output)
    require(not output.exists(),'choose a new archive directory')
    validate(directory,reference)
    traces = {identity(r):r['trace_sha256'] for r in rows(directory/'summary.csv',SUMMARY)}
    tables = {}
    for key, group in itertools.groupby(rows(directory/'policy.csv',POLICY),key=identity):
        data = {(int(r['row']),int(r['col'])):[float(r[c]) for c in POLICY[8:12]] for r in group}
        q = [v for cell in setup(key[0])[3] for v in data[cell]]
        fmt = struct.Struct('<' + str(len(q))+'f')
        block = fmt.pack(*q)
        require(list(fmt.unpack(block))==q,'Q values must be exact Float32 exports')
        tables[key] = block
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/'archive'
        stage.mkdir()
        records = {}
        for layout, group in itertools.groupby(sorted(coverage()),key=lambda key:key[0]):
            with (stage/(layout+'.f32.gz')).open('wb') as raw, gzip.GzipFile(
                    filename='',fileobj=raw,mode='wb',mtime=0) as file:
                for trial, checkpoints in itertools.groupby(group,key=lambda key:key[:-1]):
                    prefix = Prefix()
                    for key in checkpoints:
                        file.write(tables[key])
                        q = struct.unpack('<' + str(len(transitions(layout)))+'f',tables[key])
                        records[key] = derive(key,q,traces[key],prefix)
        with (stage/'records.csv.gz').open('wb') as raw, gzip.GzipFile(
                filename='',fileobj=raw,mode='wb',mtime=0) as file:
            file.write(encode(records.values(),FIELDS))
        totals = report(records)
        (stage/'cohorts.csv').write_bytes(encode(totals,list(totals[0])))
        verify(stage,reference)
        stage.rename(output)
    return totals


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify',type=Path)
    mode.add_argument('--build',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--reference',type=Path)
    args = parser.parse_args()
    if bool(args.build)!=bool(args.out):
        parser.error('--out is required with --build and cannot be used with --verify')
    totals = build(args.build,args.out,args.reference) if args.build else verify(args.verify,args.reference)
    print(f'Verified {len(coverage())} checkpoints and {len(totals)} comparisons')
