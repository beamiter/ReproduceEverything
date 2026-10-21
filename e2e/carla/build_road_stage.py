#!/usr/bin/env python3
"""Predeclared physical road/lane split from real waypoint inventories."""
import argparse,json,pathlib,copy
LIMITS=dict(recovery_cte_m=.2,recovery_heading_deg=3,goal_cte_m=.35,goal_heading_deg=5,goal_margin_m=1.,goal_radius_m=1.5,fail_on_lane_invasion=True)
# Distinct physical road IDs, not opposite lanes as train/test substitutes.
SPLITS=dict(development=[('Town01',1,-1),('Town01',2,-1),('Town01',13,1),('Town01',13,-1)],
 train=[('Town01',r,l) for r in (1,2,4,6,13) for l in (-1,1)],
 validation=[('Town01',10,-1),('Town01',20,1),('Town01',14,-1)],
 road_test=[('Town01',9,-1),('Town01',17,-1)],
 map_test=[('Town02',5,-1),('Town02',3,1),('Town02',3,-1)])
# The first discarded development candidate used road11's opposite lane.
# Keep that historical exposure out of any claim of a pristine held-out road.
HISTORICAL_DEVELOPMENT_ROADS={('Town01',11)}
NAMES={1:'one',2:'two',3:'three',4:'four',5:'five',6:'six',9:'nine',10:'ten',17:'seventeen',11:'eleven',13:'thirteen',14:'fourteen',16:'sixteen',20:'twenty'}
def build(inventories,split):
    result=[]
    for town,road,lane in SPLITS[split]:
        r=next(x for x in inventories[town]['roads'] if x['road']==road and x['lane']==lane)
        points=copy.deepcopy(r['points'])
        if r['kind']=='straight':
            start=max(0.,(r['length']-36.)/2);points=[p for p in points if start<=p['s']<=start+36.1]
            first=points[0]['s']
            for p in points:p['s']-=first
            goal=30.
        else:
            points=copy.deepcopy(r['extended_points']);goal=points[-1]['s']-4.
            if points[-1]['s']-r['length']<9.:raise ValueError('curve exit reference too short')
        base=dict(id=r['kind']+'_'+NAMES[road]+('_forward' if lane<0 else '_reverse'),kind='clear',road_kind=r['kind'],points=points,goal_s=goal,command=2,road=road,lane=lane)
        variants=[('center',0.,0.)] if split=='development' else [('center',0.,0.),('left',-.35,-2.),('right',.35,2.)] if split=='train' else [('center',0.,0.),('offset',.25,1.5)]
        for tag,offset,yaw in variants:result.append(dict(base,id=base['id']+'_'+tag,initial_offset_m=offset,initial_yaw_deg=yaw))
    maps={t for t,_,_ in SPLITS[split]};assert len(maps)==1
    return dict(format=1,map=maps.pop(),control_transport='batch',teacher='rear_axle_pursuit',teacher_gain=1.2,evaluation=LIMITS,cases=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory-root',required=True);p.add_argument('--output',required=True);a=p.parse_args();root=pathlib.Path(a.output);root.mkdir(parents=True,exist_ok=True)
    inv={t:json.loads((pathlib.Path(a.inventory_root)/(t+'-tail-inventory.json')).read_text()) for t in ('Town01','Town02')}
    for split in SPLITS:
        d=build(inv,split);(root/(split+'-catalog.json')).write_text(json.dumps(d,indent=2)+'\n')
        print(split,[(c['id'],round(c['goal_s'],2)) for c in d['cases']],flush=True)
