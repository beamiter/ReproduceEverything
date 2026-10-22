"""Deterministic nested training selection; truth annotations never enter policy."""
import csv,hashlib,pathlib
try:import tomllib as tomli
except ImportError:import tomli
LEVELS=(8,32,128,512)
TRAIN_CASES={'teacher':('left_thirteen_reverse_center','left_thirteen_reverse_left','right_thirteen_forward_center','right_thirteen_forward_right'),
             'learner':('left_thirteen_reverse_left','right_thirteen_forward_right')}
DEV_CASES={'teacher':('left_thirteen_reverse_right','right_thirteen_forward_left'),'learner':('left_thirteen_reverse_center','right_thirteen_forward_center')}
def digest(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def read_rows(teacher,dagger):
    rows=[];inputs={};offset=0
    for driver,path in [('teacher',pathlib.Path(teacher).resolve()),('learner',pathlib.Path(dagger).resolve())]:
        m=tomli.loads((path/'dataset.toml').read_text())
        if m.get('split')!='train' or m.get('control_contract')!='dual-target-v1':raise ValueError('audited TRAIN source required')
        frames={x['file']:x for x in csv.DictReader((path/'frames.csv').open())}
        controls=list(csv.DictReader((path/'control.csv').open()))
        for name in ('dataset.toml','frames.csv','control.csv'):inputs[str(path/name)]=digest(path/name)
        for i,x in enumerate(controls):
            ep=int(x['episode']);case=m['scenario_ids'][ep-1];speed=float(frames[x['file']]['speed'])
            if not case.startswith(('left_','right_')) or speed<=.5:continue
            role='train' if case in TRAIN_CASES[driver] else 'development' if case in DEV_CASES[driver] else 'unused'
            if role=='unused':continue
            rows.append(dict(index=offset+i+1,side='left' if case.startswith('left_') else 'right',driver=driver,episode=f'{driver}:{ep}',case=case,role=role,file=str(path/x['file']),tensor_sha256=x['source_sha256'],
                speed=speed,desired_steer=float(x['desired_steer']),desired_drive=float(x['desired_throttle'])-float(x['desired_brake']),progress=float(x['route_s']),cte=float(x['cte']),heading=float(x['heading'])))
        offset+=len(controls)
    if offset!=7482:raise ValueError('frozen source count changed')
    return rows,inputs

def nested_side_order(pool,anchors,maximum=256):
    if len(pool)<maximum:raise ValueError('insufficient unique side frames before training')
    by_index={r['index']:r for r in pool};chosen=[]
    for i in anchors:
        if i not in by_index:raise ValueError('anchor outside training pool')
        if i not in chosen:chosen.append(i)
    episodes=sorted({r['episode'] for r in pool})
    while len(chosen)<maximum:
        for episode in episodes:
            candidates=[r for r in pool if r['episode']==episode and r['index'] not in chosen]
            if not candidates:continue
            prior=[by_index[i]['progress'] for i in chosen if by_index[i]['episode']==episode]
            if prior:
                item=max(candidates,key=lambda r:(min(abs(r['progress']-p) for p in prior),-r['index']))
            else:
                mid=(min(r['progress'] for r in candidates)+max(r['progress'] for r in candidates))/2
                item=min(candidates,key=lambda r:(abs(r['progress']-mid),r['index']))
            chosen.append(item['index'])
            if len(chosen)==maximum:break
    return [by_index[i] for i in chosen]

def development_rows(rows,count=24):
    result=[]
    for side in ('left','right'):
        for driver in ('teacher','learner'):
            group=sorted([r for r in rows if r['role']=='development' and r['side']==side and r['driver']==driver],key=lambda x:x['index'])
            if len(group)<count:raise ValueError('development stratum insufficient before training')
            indices=[round(i*(len(group)-1)/(count-1)) for i in range(count)]
            result.extend(group[i] for i in indices)
    return result
