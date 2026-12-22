"""Validate forced-refresh GridWorld exports without simulator or ML dependencies."""
import argparse
import csv
import gzip
import hashlib
import math
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory

from check_gridworld_scale import oracle, rollout, setup
from check_gridworld_stability import close, integer, number, require

FIELDS = 'seed arm updates shortest successes traps cutoff q_mae exit_action q_right q_other_max exit_draws exit_age max_age forced_batches forced_exit trace_sha256 actions'.split()
SEEDS = (9622, *range(9628, 9652))
CHECKPOINTS = range(4500, 9001, 20)
COHORTS = {'selection':range(9652,9676), 'guard':range(9676,9700)}
LAYOUT = '8x9-gate'
CELLS = setup(LAYOUT)[3]
EXIT = 4*CELLS.index((8, 8))+4
LEFT = EXIT-1


def open_csv(path):
    return gzip.open(path, 'rt', newline='') if path.suffix=='.gz' else path.open(newline='')


def load(directory, selection=False):
    files = [p for p in (directory/'results.csv', directory/'results.csv.gz') if p.exists()]
    require(len(files)==1, 'provide exactly one results.csv or results.csv.gz')
    trials = {}
    previous = None
    with open_csv(files[0]) as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames==FIELDS, 'unexpected result columns')
        for row in reader:
            require(None not in row and None not in row.values(), 'malformed result row')
            seed, arm = integer(row['seed'], 'seed'), row['arm']
            key = seed, arm
            if selection:
                require(seed in COHORTS[selection] and arm=='per', f'unexpected selection trial {key}')
            else:
                require(seed in SEEDS and arm in ('per', 'random', 'cycle', 'omit') and
                        (arm!='omit' or seed==9622), f'unexpected trial {key}')
            if key!=previous:
                require(key not in trials, f'noncontiguous trial {key}')
                trials[key] = []
            trials[key].append(row)
            previous = key
    expected = ({(s,'per') for s in COHORTS[selection]} if selection else
                {(s,a) for s in SEEDS for a in ('per','random','cycle')} | {(9622,'omit')})
    require(set(trials)==expected, 'trial coverage differs')
    for key, rows in trials.items():
        require([integer(r['updates'], 'updates') for r in rows]==list(CHECKPOINTS), f'checkpoint coverage differs {key}')
    return trials


def forced_count(update):
    return 0 if update<5221 else (update-5221)//10+1


def validate(directory, details=False, reference=None, selection=False):
    require(not (selection and reference), 'historical reference applies only to the refresh study')
    trials = load(directory,selection)
    for (seed, arm), rows in trials.items():
        old_draws, old_forced_exit = 0, 0
        for row in rows:
            k = int(row['updates'])
            for label, value in rollout(LAYOUT, row['actions']).items():
                require(integer(row[label], label)==value, f'{label} differs at {seed}/{arm}/{k}')
            mae = number(row['q_mae'], 'q_mae')
            right, other = (number(row[n],n) for n in ('q_right','q_other_max'))
            require(mae>=0, 'negative Q mean error')
            action = integer(row['exit_action'],'exit_action')
            require(action==int(row['actions'][CELLS.index((8,8))]), 'exit action disagrees with policy')
            require((right>other and action==4) or (right<=other and action!=4), 'exit action disagrees with Q extrema')
            draws = integer(row['exit_draws'],'exit_draws')
            age, max_age = (integer(row[n],n) for n in ('exit_age','max_age'))
            count, exits = (integer(row[n],n) for n in ('forced_batches','forced_exit'))
            require(old_draws<=draws<=16*k and 0<=age<=max_age<=k, 'invalid draws or ages')
            if k > 4500:
                previous = rows[(k-4500)//20-1]
                require(draws-old_draws <= 320 and exits-old_forced_exit <= draws-old_draws,
                        'inconsistent draw increments')
                require(age == int(previous['exit_age'])+20 if draws==old_draws else age<20,
                        'exit age inconsistent with draws')
            if arm=='cycle' and k>=5400:
                require(max_age < 180, 'cycle refresh age exceeds 179 updates')
            require(count==(0 if arm=='per' else forced_count(k)), 'forced batch count differs')
            require(old_forced_exit<=exits<=16*count and exits<=draws, 'invalid forced exit count')
            require(arm not in ('per','omit') or exits==0, 'unexpected forced exit')
            require(bool(re.fullmatch('[0-9a-f]{64}',row['trace_sha256'])), 'invalid trace digest')
            old_draws, old_forced_exit = draws, exits
        base = trials[seed,'per']
        for row, baseline in zip(rows,base):
            if int(row['updates'])<=5220:
                require(all(row[f]==baseline[f] for f in FIELDS if f!='arm'), f'prefix differs for {seed}/{arm}')
    if reference:
        seen = set()
        with open_csv(reference) as file:
            for row in csv.DictReader(file):
                require((row['layout'],row['seed'],row['alpha'],row['schedule']) ==
                        (LAYOUT,'9622','0.6','step'), 'wrong historical reference')
                k = integer(row['updates'],'reference updates')
                require(k in CHECKPOINTS, 'unexpected reference checkpoint')
                require(k not in seen, 'duplicate reference checkpoint')
                seen.add(k)
                actual = trials[9622,'per'][(k-4500)//20]
                for name in ('trace_sha256','actions','shortest','successes','traps','cutoff'):
                    require(row[name]==actual[name], f'reference {name} differs at {k}')
                close(number(row['q_mae'],'reference q_mae'), float(actual['q_mae']), f'reference Q error {k}')
        require(seen==set(CHECKPOINTS), 'reference checkpoint coverage differs')
    if details:
        check_details(directory,trials)
    return len(trials), sum(map(len,trials.values()))


def check_details(directory,trials):
    require((directory/'draws.u16').stat().st_size==len(trials)*9000*16*2, 'draw file size differs')
    require((directory/'q.f32').stat().st_size==len(trials)*len(CHECKPOINTS)*280*4, 'Q file size differs')
    _, reference = oracle(LAYOUT)
    truth = [q for cell in CELLS for q in reference[cell]]
    cycle_for_seed, prefixes = {}, {}
    with (directory/'draws.u16').open('rb') as draws_file, (directory/'q.f32').open('rb') as qfile:
        for (seed, arm), rows in trials.items():
            last = [0]*280
            exit_draws = forced_exit = 0
            forced = []
            prefix = hashlib.sha256()
            for update in range(1,9001):
                raw = draws_file.read(32)
                if update<=5220:
                    prefix.update(raw)
                batch = struct.unpack('<16H',raw)
                require(all(1<=s<=280 for s in batch), f'invalid draw slot {seed}/{arm}/{update}')
                forcing = arm!='per' and update>=5221 and (update-5221)%10==0
                if forcing:
                    forced.extend(batch)
                    forced_exit += batch.count(EXIT)
                for slot in batch:
                    last[slot-1] = update
                exit_draws += batch.count(EXIT)
                if arm=='cycle' and update>=5400:
                    require(update-min(last)<=179, 'cycle refresh age exceeds 179 updates')
                if update not in CHECKPOINTS:
                    continue
                row = rows[(update-4500)//20]
                for name,value in (('exit_draws',exit_draws),('exit_age',update-last[EXIT-1]),
                                   ('max_age',update-min(last)),('forced_exit',forced_exit)):
                    require(integer(row[name],name)==value, f'{name} draw evidence differs at {seed}/{arm}/{update}')
                raw_q = qfile.read(1120)
                if update<=5220:
                    prefix.update(raw_q)
                q = struct.unpack('<280f',raw_q)
                require(all(map(math.isfinite,q)), 'nonfinite detailed Q')
                actions = ''.join(str(max(range(4),key=lambda a:q[i+a])+1) for i in range(0,280,4))
                require(actions==row['actions'], f'detailed Q actions differ at {seed}/{arm}/{update}')
                close(sum(abs(a-b) for a,b in zip(q,truth))/280,float(row['q_mae']), 'detailed Q mean error')
                close(q[EXIT-1],float(row['q_right']), 'detailed exit right Q')
                close(max(q[EXIT-4:EXIT-1]),float(row['q_other_max']), 'detailed other exit Q')
            digest = prefix.digest()
            require(seed not in prefixes or prefixes[seed]==digest, f'detailed draw prefix differs for {seed}')
            prefixes[seed] = digest
            if arm=='cycle':
                permutation = forced[:280]
                require(set(permutation)==set(range(1,281)), f'cycle is not a permutation for {seed}')
                require(all(s==permutation[i%280] for i,s in enumerate(forced)), f'cycle wrap differs for {seed}')
                cycle_for_seed[seed] = forced
            elif arm=='omit':
                cycle_for_seed['omit'] = forced
    if (9622,'omit') in trials:
        cycle, omit = cycle_for_seed[9622], cycle_for_seed['omit']
        require(omit==[LEFT if s==EXIT else s for s in cycle], 'omit forced sequence differs from substituted cycle')


def merge(parts, directory, reference=None, selection=False):
    """Preserve trial order across the CSV and both binary streams."""
    require(not directory.exists(), 'choose a new output directory')
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp)/'merged'
        stage.mkdir()
        with (stage/'results.csv').open('wb') as out:
            header = (','.join(FIELDS)+'\n').encode()
            out.write(header)
            for part in sorted(parts):
                with (part/'results.csv').open('rb') as src:
                    require(src.readline()==header, f'bad header in {part}')
                    shutil.copyfileobj(src,out)
        for name in ('draws.u16','q.f32'):
            with (stage/name).open('wb') as out:
                for part in sorted(parts):
                    with (part/name).open('rb') as src:
                        shutil.copyfileobj(src,out)
        result = validate(stage,True,reference,selection)
        stage.rename(directory)
        return result


def summarize(trials):
    """One row per seed and arm. The original failure is never pooled with fresh seeds."""
    for (seed,arm), raw in sorted(trials.items()):
        rows = [r for r in raw if int(r['updates'])>5220]
        n = len(rows)
        perfect = sum(int(r['shortest'])==70 for r in rows)
        yield dict(seed=seed, arm=arm, cohort='diagnosis' if seed==9622 else 'new',
                   checkpoints=n, perfect=perfect, zero_arrivals=sum(int(r['successes'])==0 for r in rows),
                   shortest=sum(int(r['shortest']) for r in rows), starts=70*n,
                   max_age=max(int(r['max_age']) for r in rows),
                   max_exit_age=max(int(r['exit_age']) for r in rows),
                   final_shortest=int(rows[-1]['shortest']),
                   forced_exit=int(rows[-1]['forced_exit']))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--details',action='store_true')
    parser.add_argument('--reference',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--selection',action='store_const',const='selection',help='validate seeds 9652–9675')
    mode.add_argument('--guard',dest='selection',action='store_const',const='guard',help='validate seeds 9676–9699')
    parser.add_argument('--merge',type=Path,nargs='+',metavar='PART',help='join complete shards and check details')
    parser.add_argument('--report',type=Path,help='write post-intervention counts to a new CSV')
    args = parser.parse_args()
    if args.selection and args.report:
        parser.error('use checkpoint_selection.py to report the selection study')
    if args.merge:
        trials,checkpoints = merge(args.merge,args.directory,args.reference,args.selection)
    else:
        trials,checkpoints = validate(args.directory,args.details,args.reference,args.selection)
    if args.report:
        rows = list(summarize(load(args.directory)))
        with args.report.open('x',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(f'Validated {trials} trials and {checkpoints} checkpoints')
