#!/usr/bin/env python3
"""Actual non-junction driving geometry inventory, setup/eval only, never policy input."""
import argparse,collections,json,math,pathlib,sys
from route_scenarios import angle,distance

def inventory(world,carla):
    groups=collections.defaultdict(list)
    for wp in world.get_map().generate_waypoints(.5):
        if not wp.is_junction and wp.lane_type==carla.LaneType.Driving:groups[(wp.road_id,wp.lane_id)].append(wp)
    roads=[]
    for (road,lane),wps in sorted(groups.items()):
        wps.sort(key=lambda w:w.s,reverse=lane>0)
        points=[];s=0.
        for wp in wps:
            t=wp.transform;p=dict(x=t.location.x,y=t.location.y,z=t.location.z,yaw=t.rotation.yaw,road=road,lane=lane,junction=False)
            if points:
                ds=distance(points[-1],p)
                if ds>2.:break
                if ds<.05:continue
                s+=ds
            p['s']=s;points.append(p)
        if s<12.:continue
        total=math.degrees(sum(angle(math.radians(b['yaw']-a['yaw'])) for a,b in zip(points,points[1:])))
        maxcurve=max(abs(angle(math.radians(b['yaw']-a['yaw'])))/max(distance(a,b),.01) for a,b in zip(points,points[1:]))
        kind='straight' if abs(total)<3 else 'left' if total< -10 else 'right' if total>10 else 'mild'
        extended=list(points);tail_roads=[]
        if kind in ('left','right'):
            wp=wps[-1];travel=0.
            for _ in range(24):
                candidates=wp.next(.5)
                if not candidates:break
                wp=min(candidates,key=lambda w:abs(angle(math.radians(w.transform.rotation.yaw-extended[-1]['yaw']))))
                if wp.is_junction:break
                t=wp.transform;q=dict(x=t.location.x,y=t.location.y,z=t.location.z,yaw=t.rotation.yaw,road=wp.road_id,lane=wp.lane_id,junction=wp.is_junction)
                ds=distance(extended[-1],q);travel+=ds;q['s']=extended[-1]['s']+ds;extended.append(q)
                if wp.road_id!=road:tail_roads.append(wp.road_id)
                if travel>=10.:break
        roads.append(dict(road=road,lane=lane,length=s,total_turn_deg=total,max_curvature=maxcurve,kind=kind,points=points,extended_points=extended,tail_roads=sorted(set(tail_roads))))
    return dict(map=world.get_map().name.split('/')[-1],roads=roads)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--client-path',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    sys.path.insert(0,str(pathlib.Path(a.client_path).resolve()));import carla
    client=carla.Client('127.0.0.1',25200);client.set_timeout(25);d=inventory(client.get_world(),carla)
    pathlib.Path(a.output).write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps(dict(map=d['map'],roads=[{k:v for k,v in r.items() if k!='points'} for r in d['roads']]),indent=2),flush=True)
