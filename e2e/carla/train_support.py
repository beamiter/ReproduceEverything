"""Audit legal TRAIN support and bounded exact matching; no model or simulator."""
import argparse,collections,csv,hashlib,json,math,pathlib,random,shutil,subprocess,time
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from scale_data import TRAIN_CASES,DEV_CASES,digest
from sidecar import clipped_control,bounded_control
REPO=pathlib.Path(__file__).resolve().parents[2]
CALIPERS={'speed':.25,'cte':.15,'heading':math.radians(2),'progress':1.,'desired_steer':.05,'desired_drive':.1}
WEATHER={'cloudiness':5.,'sun_altitude':5.,'sun_azimuth':15.}
BINS={'speed':[0,.5,1.5,2.5,3.5,15.01],'cte':[-1.2,-.6,-.2,.2,.6,1.2],'heading':list(map(math.radians,[-21,-8,-3,3,8,21])),'progress':[-.01,3,6,9,15,30]}

def signclass(value):return 'negative' if float(value)<-.02 else 'positive' if float(value)>.02 else 'near_zero'
def weather(seed):
    rng=random.Random(seed);return dict(cloudiness=rng.uniform(0.,35.),sun_altitude=rng.uniform(45.,80.),sun_azimuth=rng.uniform(0.,360.))
def difference(a,b,feature):
    x=abs(float(a[feature])-float(b[feature]));return min(x,360-x) if feature=='sun_azimuth' else x
def profile(name):return dict(CALIPERS,**(WEATHER if name=='state_weather' else {}))
def admissible(a,b,limits):
    return a['role']==b['role']=='train' and a['driver']==b['driver']=='learner' and a['side']==b['side'] and a['road']==b['road'] and a['lane']==b['lane'] and signclass(a['desired_steer'])==signclass(b['desired_steer']) and all(difference(a,b,k)<=v for k,v in limits.items())

def bipartite_bound(edges):
    """Maximum unconstrained matching: valid upper bound before spacing/episode rules."""
    assigned={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in assigned or augment(assigned[j],seen):assigned[j]=i;return True
        return False
    return sum(augment(i,set()) for i in range(len(edges)))

def match(anchors,candidates,limits,required=None,min_episodes=0,max_nodes=100000,max_seconds=5.):
    edges=[]
    for a in anchors:
        options=[j for j,b in enumerate(candidates) if admissible(a,b,limits)]
        options.sort(key=lambda j:(sum(difference(a,candidates[j],k)/v for k,v in limits.items()),candidates[j]['uid']))
        edges.append(options)
    upper=bipartite_bound(edges);available_eps={candidates[j]['episode'] for row in edges for j in row};started=time.monotonic();nodes=0;best=[];exhausted=False
    order=sorted(range(len(anchors)),key=lambda i:(len(edges[i]),anchors[i]['uid']))
    def search(at,selected):
        nonlocal nodes,best,exhausted
        nodes+=1
        if nodes>max_nodes or time.monotonic()-started>max_seconds:exhausted=True;return None
        if len(selected)>len(best):best=list(selected)
        episodes={candidates[j]['episode'] for _,j in selected}
        if len(selected)==target:return list(selected) if len(episodes)>=min_episodes else None
        if at==len(order) or len(selected)+len(order)-at<target:return None
        possible=episodes|{candidates[j]['episode'] for i in order[at:] for j in edges[i]}
        if len(possible)<min_episodes:return None
        i=order[at];chosen=[candidates[j] for _,j in selected]
        for j in edges[i]:
            b=candidates[j]
            if any(b['tensor_sha256']==x['tensor_sha256'] or (b['episode']==x['episode'] and abs(int(b['source_frame'])-int(x['source_frame']))<3) for x in chosen):continue
            found=search(at+1,selected+[(i,j)])
            if found is not None or exhausted:return found
        return search(at+1,selected)
    if required is not None and (upper<required or len(available_eps)<min_episodes):
        status='infeasible';pairs=[];proof='unconstrained matching/eligible episode upper bound'
    else:
        status=None;pairs=[];proof=None
        targets=[required] if required is not None else range(upper,-1,-1)
        for target in targets:
            found=search(0,[])
            if found is not None:status='feasible' if required is not None else 'optimal';pairs=found;proof='bounded exact deterministic search completed';break
            if exhausted:status='budget_exhausted';pairs=best;proof='no infeasibility/optimality claim';break
        if status is None:status='infeasible';proof='all assignments exhausted under fixed rules'
    pairs=sorted(pairs);return dict(status=status,proven=status!='budget_exhausted',pairs=[dict(anchor=i,candidate=j) for i,j in pairs],matched=len(pairs),episodes=sorted({candidates[j]['episode'] for _,j in pairs}),unconstrained_upper=upper,eligible_episodes=sorted(available_eps),edges_per_anchor=[len(x) for x in edges],nodes=nodes,seconds=time.monotonic()-started,proof=proof)

def read_csv(path):
    with pathlib.Path(path).open() as f:return list(csv.DictReader(f))
def describe(rows):
    result=dict(frames=len(rows),unique_images=len({r['tensor_sha256'] for r in rows}),unique_policy_inputs=len({r['policy_input_hash'] for r in rows}),episodes=sorted({r['episode'] for r in rows}),moving_frames=sum(r['speed']>.5 for r in rows),signs=dict(collections.Counter(signclass(r['desired_steer']) for r in rows)))
    result['ranges']={k:dict(min=min(r[k] for r in rows),mean=sum(r[k] for r in rows)/len(rows),max=max(r[k] for r in rows)) for k in [*CALIPERS,*WEATHER]} if rows else {}
    return result

def native_rows(paths):
    rows=[];hashes={};offset=0;excluded=collections.Counter()
    assert len(paths) in (3,4)
    for source,path in zip(('old_teacher','old_learner','new_learner','directed_learner'),map(pathlib.Path,paths)):
        meta=tomli.loads((path/'dataset.toml').read_text());frames=read_csv(path/'frames.csv');controls=read_csv(path/'control.csv');assert len(frames)==len(controls)==meta['samples'] and meta['split']=='train' and meta['control_contract']=='dual-target-v1'
        if source=='directed_learner':assert offset==8366 and 0<len(controls)<=600 and len(meta['results'])==6
        for n in ('dataset.toml','frames.csv','control.csv'):hashes[str(path/n)]=digest(path/n)
        previous={};last={}
        for i,(c,f) in enumerate(zip(controls,frames)):
            assert all(c[k]==f[k] for k in ('file','episode','source_frame','target_frame'));ep=int(c['episode']);assert int(c['target_frame'])==int(c['source_frame'])+1
            assert ep not in last or last[ep]==int(c['source_frame']);last[ep]=int(c['target_frame'])
            raw=tuple(float(c['raw_'+k]) for k in ('steer','throttle','brake'));desired=tuple(float(c['desired_'+k]) for k in ('steer','throttle','brake'));recommended=tuple(float(c['recommended_'+k]) for k in ('steer','throttle','brake'));requested=tuple(float(c['requested_'+k]) for k in ('steer','throttle','brake'));executed=tuple(float(c['executed_'+k]) for k in ('steer','throttle','brake'));prior=float(c['previous_actual']);assert abs(prior-previous.get(ep,0.))<1e-6;previous[ep]=executed[0]
            for a,b in ((desired,clipped_control(raw)),(recommended,bounded_control(raw,prior,.05)),(executed,bounded_control(requested,prior,.05))):assert max(abs(x-y) for x,y in zip(a,b))<1e-5
            driver='teacher' if source=='old_teacher' else 'learner';assert c['driver']==driver
            if driver=='teacher':assert max(abs(x-y) for x,y in zip(executed,recommended))<1e-5
            case=meta['scenario_ids'][ep-1]
            if not case.startswith(('left_','right_')):excluded['noncurve_rows']+=1;continue
            role='train' if source in ('new_learner','directed_learner') or case in TRAIN_CASES[driver] else 'development' if case in DEV_CASES[driver] else 'unused'
            if role=='unused':excluded['unused_curve_rows']+=1;continue
            command=int(meta['episode_commands'][ep-1]);assert command==2
            file=path/c['file'];binary=file.read_bytes();assert len(binary)==7680
            pixels=np.asarray(np.frombuffer(binary,dtype=np.uint8).reshape(40,64,3).transpose(1,0,2),dtype=np.float32)/np.float32(255)
            tensor=pixels.tobytes(order='F');assert hashlib.sha256(tensor).hexdigest()==c['source_sha256'];hashes[str(file)]=hashlib.sha256(binary).hexdigest()
            speed=float(np.float32(f['speed']));context=np.asarray([np.float32(speed)/np.float32(8),0,1,0],dtype=np.float32).tobytes();actual_hash=hashlib.sha256(tensor+context).hexdigest()
            episode=('teacher:' if source=='old_teacher' else 'learner:' if source=='old_learner' else 'learnerdirected:' if source=='directed_learner' else 'learnernew:')+str(ep);seed=int(meta['results'][ep-1]['seed']);side='left' if case.startswith('left') else 'right'
            family='new_learner' if source=='directed_learner' else source
            rows.append(dict(index=offset+i+1,uid=source+':'+str(ep)+':'+c['source_frame'],source_family=family,collection_dataset=source,side=side,driver=driver,episode=episode,case=case,role=role,road=13,lane=1 if side=='left' else -1,file=str(file),tensor_sha256=c['source_sha256'],policy_input_hash=actual_hash,speed=speed,desired_steer=desired[0],desired_drive=desired[1]-desired[2],cte=float(c['cte']),heading=float(c['heading']),progress=float(c['route_s']),source_frame=int(c['source_frame']),seed=seed,command=command,**weather(seed)))
        offset+=len(controls)
    assert offset==8366 if len(paths)==3 else 8366<offset<=8966
    return rows,hashes,dict(excluded)

def freeze(args,root):
    if root.exists() and any(root.iterdir()):raise ValueError('output must be empty')
    root.mkdir(parents=True);paths=[pathlib.Path(getattr(args,n)).resolve() for n in ('teacher_data','dagger_data','new_data')];reference=pathlib.Path(args.reference).resolve();dev=pathlib.Path(args.development).resolve()
    if getattr(args,'directed_data',None):paths.append(pathlib.Path(args.directed_data).resolve())
    files=[p/n for p in paths for n in ('dataset.toml','frames.csv','control.csv')]+[reference,dev]
    sources=[REPO/'e2e/carla/train_support.py',REPO/'e2e/carla/test_train_support.py',REPO/'e2e/carla/scale_data.py',REPO/'e2e/carla/sidecar.py',REPO/'docs/CARLA_TRAIN_SUPPORT.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),paths=list(map(str,paths)),reference=str(reference),development=str(dev),input_hashes={str(p):digest(p) for p in files},sources={str(p.relative_to(REPO)):digest(p) for p in sources},moving_speed_gt=.5,sign_threshold=.02,profiles={'state':CALIPERS,'state_weather':dict(CALIPERS,**WEATHER)},weather_caveat='expected unchanged seeded recipe only,not directly observed weather or pixel equivalence',bins=BINS,source_roles='old fixed TRAIN recovery8/side from1episode vs new learner TRAIN pool,required>=3 independent resets/side; teacher112 common,never substitute teacher for learner',required_pairs_per_side=8,required_new_episodes_per_side=3,min_source_frame_gap=3,no_replacement=True,unique_rgb=True,node_budget_per_query=100000,seconds_per_query=5,max_queries=8,solver='deterministic exhaustive assignment with bipartite/episode upper bounds; budget_exhausted is unknown,not infeasible',selection='same side/road/lane/learner role+exact target sign; all hard calipers simultaneously; candidate order normalized L1 then UID,anchors most constrained first; no later relaxation',manifest_gate='full8 and>=3new episodes on both sides; state-only is explicitly weather-uncontrolled; weather profile qualifies only expected weather bounds,not full causal equivalence',gap_reporting='8 minus proven cardinality upper bound is a necessary frame-slot lower bound,not a guaranteed physically achievable collection minimum',fits=0,carla=0,heldout=0,publish=False,upload=False)
    if getattr(args,'fixed_protocol',None):
        original_path=pathlib.Path(args.fixed_protocol).resolve();original=json.loads(original_path.read_text())
        keys=('profiles','bins','moving_speed_gt','sign_threshold','required_pairs_per_side','required_new_episodes_per_side','min_source_frame_gap','no_replacement','unique_rgb','node_budget_per_query','seconds_per_query','max_queries','solver','selection','manifest_gate')
        assert all(plan[k]==original[k] for k in keys),'frozen matching rule changed'
        assert digest(reference)==original['input_hashes'][original['reference']] and digest(dev)==original['input_hashes'][original['development']],'anchor or reference changed'
        plan['original_frozen_protocol']=dict(path=str(original_path),sha256=digest(original_path),rules_checked=list(keys),unchanged=True)
    (root/'contract.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n');(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        target=root/'source'/p.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    return plan

def write_csv(path,rows,fields=None):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

def audit(root):
    plan=json.loads((root/'contract.json').read_text())
    for p,h in plan['input_hashes'].items():assert digest(p)==h,p
    rows,inputs,excluded=native_rows(plan['paths']);train=[r for r in rows if r['role']=='train'];dev=[r for r in rows if r['role']=='development'];byindex={r['index']:r for r in rows}
    assert not ({r['episode'] for r in train}&{r['episode'] for r in dev})
    rgb_leak={r['tensor_sha256'] for r in train}&{r['tensor_sha256'] for r in dev};input_leak={r['policy_input_hash'] for r in train}&{r['policy_input_hash'] for r in dev};assert not rgb_leak and not input_leak
    original=read_csv(plan['reference']);pool=[byindex[int(x['index'])] for x in original];assert len(pool)==128 and all(x['role']=='train' for x in pool)
    for a,b in zip(original,pool):assert a['tensor_sha256']==b['tensor_sha256'] and abs(float(a['desired_steer'])-b['desired_steer'])<1e-6
    refs={s:[r for r in pool if r['side']==s and r['driver']=='learner'] for s in ('left','right')};assert all(len(v)==8 and len({r['episode'] for r in v})==1 for v in refs.values())
    reference_ids={int(x['index']) for x in read_csv(plan['development'])};dev_reference=[r for r in dev if r['index'] in reference_ids];assert len(dev_reference)==96
    inventory={}
    for side in ('left','right'):
        for source in ('old_teacher','old_learner','new_learner'):
            for sign in ('negative','near_zero','positive'):
                group=[r for r in train if r['side']==side and r['source_family']==source and signclass(r['desired_steer'])==sign];inventory[side+'/'+source+'/'+sign]=describe(group)
    episodes={ep:describe([r for r in train if r['episode']==ep]) for ep in sorted({r['episode'] for r in train})}
    cells={}
    for side in ('left','right'):
        groups={}
        for source in ('old_learner','new_learner'):
            counter=collections.Counter();eps=collections.defaultdict(set)
            for r in train:
                if r['side']!=side or r['source_family']!=source or r['speed']<=.5:continue
                cell=(signclass(r['desired_steer']),*(int(np.searchsorted(BINS[k],r[k],side='right')-1) for k in BINS));counter[str(cell)]+=1;eps[str(cell)].add(r['episode'])
            groups[source]={'counts':dict(counter),'episode_counts':{k:len(v) for k,v in eps.items()}}
        common=set(groups['old_learner']['counts'])&set(groups['new_learner']['counts']);cells[side]=dict(groups,common_cells=sorted(common),caveat='coarse cells descriptive,not strict comparability; edges use joint hard tolerances')
    result=dict(train=describe(train),eligible_moving_train=describe([r for r in train if r['speed']>.5]),inventory=inventory,episodes=episodes,joint_cells=cells,development_reference96=describe(dev_reference),unused=excluded,leakage=dict(episode=0,rgb=0,policy_input=0),profiles={},fits=0,carla=0,heldout=0)
    for tier,limits in plan['profiles'].items():
        result['profiles'][tier]={};pairs_all={}
        for side in ('left','right'):
            anchors=refs[side];candidates=sorted([r for r in train if r['side']==side and r['source_family']=='new_learner' and r['speed']>.5],key=lambda r:r['uid'])
            partial=match(anchors,candidates,limits);goal=match(anchors,candidates,limits,required=8,min_episodes=3)
            pairs=[dict(anchor_uid=anchors[x['anchor']]['uid'],candidate_uid=candidates[x['candidate']]['uid'],anchor_index=anchors[x['anchor']]['index'],candidate_index=candidates[x['candidate']]['index'],candidate_episode=candidates[x['candidate']]['episode'],**{k:difference(anchors[x['anchor']],candidates[x['candidate']],k) for k in limits}) for x in partial['pairs']]
            folder=root/tier/side;folder.mkdir(parents=True);write_csv(folder/'partial-pairs.csv',pairs,fields=['anchor_uid','candidate_uid','anchor_index','candidate_index','candidate_episode',*limits])
            exclusions=[]
            for i,a in enumerate(anchors):
                same=[b for b in candidates if signclass(a['desired_steer'])==signclass(b['desired_steer'])];reasons={k:sum(difference(a,b,k)>v for b in same) for k,v in limits.items()}
                nearest=min(same,key=lambda b:(sum(difference(a,b,k)/v for k,v in limits.items()),b['uid'])) if same else None
                exclusions.append(dict(anchor_uid=a['uid'],anchor_state={k:a[k] for k in [*limits,'source_frame','desired_steer']},eligible_joint_edges=partial['edges_per_anchor'][i],same_sign_candidates=len(same),individual_violation_counts_overlap=reasons,nearest_is_not_match=dict(uid=nearest['uid'],violations={k:difference(a,nearest,k) for k,v in limits.items() if difference(a,nearest,k)>v}) if nearest else None))
            upper=partial['matched'] if partial['status']=='optimal' else partial['unconstrained_upper'];lower_gap=max(0,8-upper);episode_gap=max(0,3-len(goal['eligible_episodes']))
            result['profiles'][tier][side]=dict(reference=describe(anchors),candidate_pool=describe(candidates),maximum_partial=partial,full_goal=goal,matched_pairs=pairs,max_matched_differences={k:max([x[k] for x in pairs],default=None) for k in limits},excluded_anchors=exclusions,necessary_missing_frame_slots_lower_bound=lower_gap,necessary_new_reset_lower_bound=max(episode_gap,1 if lower_gap else 0),lower_bound_is_not_sufficient_or_physical_reachability=True)
            pairs_all[side]=[candidates[x['candidate']] for x in goal['pairs']] if goal['status']=='feasible' else []
            print(tier,side,'partial',partial['matched'],partial['status'],'upper',partial['unconstrained_upper'],'full_goal',goal['status'],flush=True)
        ready=all(result['profiles'][tier][s]['full_goal']['status']=='feasible' for s in ('left','right'));result['profiles'][tier]['full_manifest_ready']=ready
        if ready:
            newpool=[]
            for side in ('left','right'):newpool.extend([r for r in pool if r['side']==side and r['driver']=='teacher']+pairs_all[side])
            assert len(newpool)==128 and len({r['tensor_sha256'] for r in newpool})==128
            write_csv(root/tier/'old128.csv',pool);write_csv(root/tier/'new128.csv',newpool)
            (root/tier/'manifest-hashes.json').write_text(json.dumps({n:digest(root/tier/n) for n in ('old128.csv','new128.csv')},indent=2)+'\n')
    (root/'inputs-verified.json').write_text(json.dumps(inputs,indent=2,sort_keys=True)+'\n');(root/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    write_csv(root/'train-inventory.csv',train)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--action',choices=['freeze','audit'],required=True);parser.add_argument('--output',required=True)
    for name in ('teacher-data','dagger-data','new-data','reference','development','directed-data','fixed-protocol'):parser.add_argument('--'+name)
    args=parser.parse_args();root=pathlib.Path(args.output).resolve()
    if args.action=='freeze':
        if not all(getattr(args,n) for n in ('teacher_data','dagger_data','new_data','reference','development')):parser.error('freeze source paths required')
        freeze(args,root);print('protocol frozen; no matching,models or simulation run')
    else:
        if (root/'result.json').exists():parser.error('result exists; refuse duplicate audit')
        audit(root)
