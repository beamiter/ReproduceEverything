"""Select matched TRAIN-only recovery-source arms; no model evaluation or fitting."""
import argparse,csv,json,math,pathlib,statistics
try:import tomllib as tomli
except ImportError:import tomli
from scale_data import digest
from control_diagnostics import audit_dataset

def read_csv(p):
    with pathlib.Path(p).open() as f:return list(csv.DictReader(f))

def match_recovery(targets,candidates):
    """Six independently reset episodes/side; quotas2,2,1,1,1,1, no adjacent substitute."""
    episodes=sorted({r['episode'] for r in candidates},key=lambda e:int(e.split(':')[-1]))
    if len(targets)!=8 or len(episodes)!=6:raise ValueError('eight targets and six reset episodes required')
    selected=[];pairs=[]
    units={'speed':.5,'cte':.25,'heading':math.radians(4),'progress':3.}
    for i,t in enumerate(targets):
        episode=episodes[i%6];prior=[int(x['source_frame']) for x in selected if x['episode']==episode]
        options=[x for x in candidates if x['episode']==episode and all(abs(int(x['source_frame'])-p)>=3 for p in prior)]
        if not options:raise ValueError('episode lacks required unique temporally spaced moving frames')
        distance=lambda x:sum(((float(x[k])-float(t[k]))/u)**2 for k,u in units.items())
        x=min(options,key=lambda x:(distance(x),int(x['index'])))
        selected.append(x);deltas={k:float(x[k])-float(t[k]) for k in units}
        pairs.append(dict(old_index=int(t['index']),new_index=int(x['index']),episode=episode,deltas=deltas,normalized_distance=math.sqrt(distance(x)),within_all_calipers=all(abs(deltas[k])<=u for k,u in units.items())))
    if len({x['tensor_sha256'] for x in selected})!=8:raise ValueError('not eight unique native images')
    return selected,pairs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('old-manifest','new-data','output'):p.add_argument('--'+n,required=True)
    a=p.parse_args();root=pathlib.Path(a.output).resolve()
    if root.exists() and any(root.iterdir()):p.error('output must be empty')
    old=pathlib.Path(a.old_manifest).resolve();new=pathlib.Path(a.new_data).resolve()
    controls,episodes=audit_dataset(new);meta=tomli.loads((new/'dataset.toml').read_text());frames={r['file']:r for r in read_csv(new/'frames.csv')}
    timing=read_csv(new.parent/'timing.csv')
    if len(episodes)!=12 or len(timing)!=len(controls) or any(r['driver']!='learner' for r in controls):raise ValueError('all12 learner-state resets and complete timing required')
    for c,t in zip(controls,timing):
        if any(c[k]!=t[k] for k in ('episode','source_frame','target_frame')) or abs(float(t['target_time'])-float(t['source_time'])-.05)>1e-5:raise ValueError('timestamp/frame alignment')
    candidates=[]
    for i,c in enumerate(controls):
        ep=int(c['episode']);case=meta['scenario_ids'][ep-1];v=float(frames[c['file']]['speed'])
        if v<=.5:continue
        candidates.append(dict(index=7482+i+1,side=case.split('_')[0],driver='learner',episode='learnernew:'+str(ep),case=case,role='train',file=str(new/c['file']),tensor_sha256=c['source_sha256'],speed=v,desired_steer=c['desired_steer'],desired_drive=float(c['desired_throttle'])-float(c['desired_brake']),progress=c['route_s'],cte=c['cte'],heading=c['heading'],source_frame=c['source_frame']))
    pool=read_csv(old/'pool.csv');dev=read_csv(old/'development.csv');replacement=[];pairs={}
    for side in ('left','right'):
        teachers=[x for x in pool if x['side']==side and x['driver']=='teacher'];targets=[x for x in pool if x['side']==side and x['driver']=='learner']
        chosen,pairs[side]=match_recovery(targets,[x for x in candidates if x['side']==side])
        replacement.extend(teachers+chosen)
    for arm in (pool,replacement):
        if len(arm)!=128 or len({x['tensor_sha256'] for x in arm})!=128:raise ValueError('unique128 required')
        if {x['episode'] for x in arm}&{x['episode'] for x in dev} or {x['tensor_sha256'] for x in arm}&{x['tensor_sha256'] for x in dev}:raise ValueError('development leak')
    root.mkdir(parents=True,exist_ok=True)
    for name,data in [('old_two',pool),('new_twelve',replacement)]:
        with (root/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(pool[0]));w.writeheader();w.writerows(data)
    (root/'development.csv').write_bytes((old/'development.csv').read_bytes())
    inputs={str(p):digest(p) for p in [old/'pool.csv',old/'development.csv',new/'dataset.toml',new/'control.csv',new/'frames.csv',new.parent/'timing.csv']}
    for x in pool+replacement+dev:inputs[x['file']]=digest(x['file'])
    coverage={}
    for name,data in [('old_two',pool),('new_twelve',replacement)]:
        coverage[name]={}
        for side in ('left','right'):
            group=[x for x in data if x['driver']=='learner' and x['side']==side]
            coverage[name][side]=dict(unique_images=len(group),episodes=sorted({x['episode'] for x in group}),stats={k:dict(min=min(float(x[k]) for x in group),mean=statistics.mean(float(x[k]) for x in group),max=max(float(x[k]) for x in group)) for k in ('speed','cte','heading','progress','desired_steer')})
    result=dict(inputs=inputs,manifests={str(p.name):digest(p) for p in root.glob('*.csv')},pairs=pairs,coverage=coverage,new_collected_frames=len(controls),new_collected_episodes=len(episodes),new_moving_frames=len(candidates),collection_results=meta['results'],selection_uses_train_truth_only=True,caveat='different initial conditions,seeded light,render history and state coverage remain confounded; same frozen learner and all failures retained; independently reset does not imply independent road/weather distribution')
    (root/'selection.json').write_text(json.dumps(result,indent=2)+'\n');(root/'selection.sha256').write_text(digest(root/'selection.json')+'\n')
    print(json.dumps({k:result[k] for k in ('new_collected_frames','new_collected_episodes','new_moving_frames','coverage')},indent=2))
if __name__=='__main__':main()
