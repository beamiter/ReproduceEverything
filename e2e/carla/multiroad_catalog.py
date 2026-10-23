"""Geometry-only route construction and map-qualified physical split checks."""
import copy
NAMES={10:'ten',11:'eleven',17:'seventeen',19:'nineteen',20:'twenty',22:'twenty_two'}

def build(inventory,reference,road_ids,prefix):
    out=copy.deepcopy(reference);out['map']=inventory['map'];out['cases']=[];out['quality_max_resets']=4
    for road in road_ids:
        for lane in (-1,1):
            r=next(x for x in inventory['roads'] if x['road']==road and x['lane']==lane);points=copy.deepcopy(r['extended_points'] if r['kind']!='straight' else r['points'])
            if r['kind']=='straight':
                if r['length']<36:raise ValueError('36m straight route unavailable')
                start=(r['length']-36)/2;points=[p for p in points if start<=p['s']<=start+36.1];first=points[0]['s']
                for p in points:p['s']-=first
                goal=30.
            else:
                if points[-1]['s']-r['length']<9:raise ValueError('full curve exit not available')
                goal=points[-1]['s']-4
            direction='forward' if lane<0 else 'reverse';kind=r['kind'];name=NAMES[road]+'_'+direction
            out['cases'].append(dict(id=prefix+'_'+kind+'_'+name,kind='clear',road_kind=kind,road=road,lane=lane,points=points,goal_s=goal,command=2,
                initial_offset_m=0.,initial_yaw_deg=0.,target_offset_m=0.,target_yaw_deg=0.,probe_spawn_s=3.5,bounded_landing=True,probe_stage='early',probe_heading='negative',readiness_profile='center',side=kind,condition=name,
                geometry=dict(length=r['length'],total_turn_deg=r['total_turn_deg'],max_curvature=r['max_curvature'],tail_roads=r['tail_roads'])))
    return out

def physical_roads(catalog):return {(catalog['map'],p['road']) for c in catalog['cases'] for p in c['points']}

def validate(train,development,test):
    groups={k:physical_roads(v) for k,v in [('train',train),('development',development),('test',test)]}
    # Include the permitted old TRAIN pool and both original curve exits.
    groups['train']|={('Town01',r) for r in (3,13,15)}
    for a,b in [('train','development'),('train','test'),('development','test')]:
        if groups[a]&groups[b]:raise ValueError('physical route/tail overlap '+a+'/'+b)
    forbidden={('Town01',r) for r in (7,8,12,14)}
    if groups['train']&forbidden:raise ValueError('previous failed evaluation roads cannot become TRAIN')
    legacy={('Town02',r) for r in (2,6,14,18,252,283,383,3,5,12,15)}
    if groups['development']&legacy:raise ValueError('legacy heldout route in development')
    return {k:sorted(v) for k,v in groups.items()}
