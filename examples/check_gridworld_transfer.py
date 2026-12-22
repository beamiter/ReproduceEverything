"""Validate and merge disjoint raw GridWorld transfer study shards."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from check_gridworld_scale import COUNTS, LAYOUTS, POLICY, SUMMARY, identity, oracle, rollout, setup
from check_gridworld_stability import close, integer, number, require


def rows(path, columns):
    with path.open(newline='') as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames==columns, f'unexpected columns in {path}')
        for row in reader:
            require(None not in row and None not in row.values(), f'malformed row in {path}')
            yield row


def coverage():
    expected = set()
    for layout in LAYOUTS:
        factor = setup(layout)[-1]
        expected.update(itertools.product([layout], range(9700,9712), ('0.0','0.6'),
                                          ('constant','step'), (k*factor for k in range(600,2401,100))))
    expected.update(itertools.product(['8x9-gate'], (9679,9692), ['0.6'], ['step'], range(3000,12001,500)))
    return expected


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,allow_nan=False,separators=(',',':')).encode()).digest()


def validate(directory, reference=None):
    directory = Path(directory)
    expected, summaries = coverage(), {}
    for row in rows(directory/'summary.csv',SUMMARY):
        key = identity(row)
        require(key in expected and key not in summaries, f'unexpected or duplicate summary {key}')
        require(bool(re.fullmatch('[a-f0-9]{64}',row['trace_sha256'])), f'invalid trace {key}')
        for name,value in rollout(key[0],row['actions']).items():
            require(integer(row[name],name)==value,f'{name} rollout differs at {key}')
        mae,maximum = (number(row[k],k) for k in ('q_mae','q_max_error'))
        require(0<=mae<=maximum,f'invalid Q errors at {key}')
        summaries[key] = row
    require(set(summaries)==expected,'summary Cartesian coverage differs')
    truth = {layout:oracle(layout)[1] for layout in LAYOUTS}
    fingerprints, seen, previous_draws = {}, set(), {}
    def check_policy(key,policy):
        require(key not in seen,f'noncontiguous or repeated checkpoint {key}')
        seen.add(key)
        cells = setup(key[0])[3]
        require(set(policy)==set(cells),f'missing cells at {key}')
        values = [policy[c] for c in cells]
        require(''.join(str(p[0]) for p in values)==summaries[key]['actions'],f'actions disagree at {key}')
        errors = [abs(q-ref) for c in cells for q,ref in zip(policy[c][1],truth[key[0]][c])]
        close(sum(errors)/len(errors),float(summaries[key]['q_mae']),f'Q mean error {key}')
        close(max(errors),float(summaries[key]['q_max_error']),f'Q max error {key}')
        draws = [n for p in values for n in p[2]]
        require(sum(draws)==16*key[-1],f'draw total differs at {key}')
        trial = key[:-1]
        if trial in previous_draws:
            before,counts = previous_draws[trial]
            require(before<key[-1] and all(a<=b for a,b in zip(counts,draws)),f'cumulative draw order differs at {key}')
        previous_draws[trial] = key[-1],draws
        fingerprints[key] = fingerprint(values),fingerprint(draws)
    current,policy = None,{}
    for row in rows(directory/'policy.csv',POLICY):
        key = identity(row)
        require(key in expected,f'unexpected policy identifier {key}')
        if current is not None and key!=current:
            check_policy(current,policy)
            policy = {}
        current = key
        cell = integer(row['row'],'row'),integer(row['col'],'col')
        require(cell in setup(key[0])[3] and cell not in policy,f'invalid or duplicate cell at {key}, {cell}')
        q = [number(row[k],k) for k in POLICY[8:12]]
        action = integer(row['action'],'action')
        require(action==q.index(max(q))+1,f'first argmax differs at {key}, {cell}')
        policy[cell] = action,q,[integer(row[k],k) for k in POLICY[12:]]
    if current is not None:
        check_policy(current,policy)
    require(seen==expected,'policy Cartesian coverage differs')
    for key in sorted(expected):
        layout,seed,alpha,schedule,k = key
        other = layout,seed,alpha,'constant',k
        if schedule!='step' or other not in expected:
            continue
        if k<=600:
            require(all(summaries[key][f]==summaries[other][f] for f in SUMMARY[5:]),f'paired summary prefix differs at {key}')
            require(fingerprints[key][0]==fingerprints[other][0],f'paired Q/draw prefix differs at {key}')
        if alpha=='0.0':
            require(fingerprints[key][1]==fingerprints[other][1],f'uniform draws differ at {key}')
    if reference:
        required = {(s,k) for s in (9679,9692) for k in range(4500,9001,500)}
        matched = set()
        path = Path(reference)
        opener = gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt',newline='') as file:
            reader = csv.DictReader(file)
            require(reader.fieldnames is not None and {'seed','updates','actions','trace_sha256'}<=set(reader.fieldnames), 'reference columns missing')
            for row in reader:
                require(None not in row and None not in row.values(),'malformed reference row')
                pair = integer(row['seed'],'reference seed'),integer(row['updates'],'reference updates')
                if pair not in required:
                    continue
                require(pair not in matched,f'duplicate reference {pair}')
                matched.add(pair)
                actual = summaries['8x9-gate',pair[0],'0.6','step',pair[1]]
                require(all(actual[f]==row[f] for f in ('actions','trace_sha256')),f'historical trace/actions differ at {pair}')
        require(matched==required,'historical control coverage differs')
    return len(summaries), sum(len(setup(key[0])[3]) for key in seen)


def merge(parts,directory,reference=None):
    directory = Path(directory)
    parts = [Path(p) for p in parts]
    require(parts and len(set(p.resolve() for p in parts))==len(parts),'provide distinct nonempty shard directories')
    require(not directory.exists(),'choose a new merged directory')
    directory.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp)/'merged'
        stage.mkdir()
        for name,columns in (('summary.csv',SUMMARY),('policy.csv',POLICY)):
            with (stage/name).open('w',newline='') as file:
                writer = csv.DictWriter(file,fieldnames=columns,lineterminator='\n')
                writer.writeheader()
                for part in sorted(parts):
                    writer.writerows(rows(part/name,columns))
        result = validate(stage,reference)
        stage.rename(directory)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--merge',type=Path,nargs='+',metavar='PART')
    parser.add_argument('--reference',type=Path)
    args = parser.parse_args()
    checkpoints,cells = merge(args.merge,args.directory,args.reference) if args.merge else validate(args.directory,args.reference)
    print(f'Validated {checkpoints} checkpoints and {cells} detailed policy cells')
