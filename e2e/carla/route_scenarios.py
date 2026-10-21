"""Geometry for simulation setup/teacher/scoring only; never a policy input."""
import math


def angle(x):return math.atan2(math.sin(x),math.cos(x))
def distance(a,b):return math.hypot(a['x']-b['x'],a['y']-b['y'])


def project(points,x,y,previous_s=0.,window=12.):
    """Local arc projection prevents jumping across loops/intersections."""
    best=None
    for a,b in zip(points,points[1:]):
        if b['s']<previous_s-3 or a['s']>previous_s+window:continue
        dx,dy=b['x']-a['x'],b['y']-a['y'];length2=dx*dx+dy*dy
        t=max(0.,min(1.,((x-a['x'])*dx+(y-a['y'])*dy)/max(length2,1e-9)))
        px,py=a['x']+t*dx,a['y']+t*dy
        candidate=(math.hypot(x-px,y-py),a['s']+t*(b['s']-a['s']),math.atan2(dy,dx))
        if best is None or candidate[0]<best[0]:best=candidate
    if best is None:raise ValueError('route projection has no local segment')
    return best


def score(points,x,y,yaw,speed,previous_s,goal_s,stop_goal=False,clearance=999.,collisions=0):
    cte,s,heading=project(points,x,y,previous_s)
    goal=min(points,key=lambda p:abs(p['s']-goal_s))
    goal_distance=math.hypot(x-goal['x'],y-goal['y'])
    heading_error=abs(angle(yaw-heading))
    terminal=0
    if collisions:terminal=2
    elif cte>1.1:terminal=3
    elif s<previous_s-1.5 or s>previous_s+3.:terminal=4
    elif clearance<1.5:terminal=2
    reached=(s>=goal_s-2 and goal_distance<=2.5 and heading_error<=math.radians(25) and cte<=.8)
    if stop_goal:reached=reached and speed<.25 and clearance>=2.
    if terminal==0 and reached:terminal=1
    return {'s':s,'total':goal_s,'goal_distance':goal_distance,'heading_error':heading_error,
            'cte':cte,'clearance':clearance,'terminal':terminal}


def waypoint_record(wp,s):
    t=wp.transform
    return {'x':t.location.x,'y':t.location.y,'z':t.location.z,'yaw':t.rotation.yaw,
            's':s,'road':wp.road_id,'lane':wp.lane_id,'junction':wp.is_junction}


def trace(start,preference,length=45.):
    path=[start];arc=[0.];branches=0
    while arc[-1]<length and len(path)<100:
        candidates=path[-1].next(2.)
        if not candidates:break
        origin=path[-1].transform;old=math.radians(origin.rotation.yaw)
        def turn(w):
            future=w.next(7.)
            t=(future[0] if future else w).transform
            return angle(math.atan2(t.location.y-origin.location.y,t.location.x-origin.location.x)-old)
        if len(candidates)>1:
            branches+=1
            selected=min(candidates,key=turn) if preference=='left' else max(candidates,key=turn) if preference=='right' else min(candidates,key=lambda w:abs(turn(w)))
        else:selected=candidates[0]
        p,q=path[-1].transform.location,selected.transform.location
        step=math.hypot(q.x-p.x,q.y-p.y)
        if step<.1:break
        path.append(selected);arc.append(arc[-1]+step)
    return [waypoint_record(w,s) for w,s in zip(path,arc)],branches


def catalog(world,carla,excluded_roads=()):
    """Deterministic geometry selection, before any neural run or test tuning."""
    waypoints=sorted(world.get_map().generate_waypoints(5.),key=lambda w:(w.road_id,w.lane_id,w.s))
    excluded=set(excluded_roads)
    def permitted(path):return not any(p['road'] in excluded for p in path)
    selected=None;fallback={}
    for start in waypoints:
        if start.is_junction or start.lane_type!=carla.LaneType.Driving:continue
        left,lb=trace(start,'left');right,rb=trace(start,'right')
        if not permitted(left) or not permitted(right):continue
        if min(left[-1]['s'],right[-1]['s'])<40:continue
        initial=math.radians(left[0]['yaw'])
        ly=angle(math.radians(left[-1]['yaw'])-initial);ry=angle(math.radians(right[-1]['yaw'])-initial)
        if ly<-.4:fallback.setdefault('left',left)
        if ry>.4:fallback.setdefault('right',right)
        if lb and rb and ly<-.4 and ry>.4 and distance(left[-1],right[-1])>15:
            # Require a shared approach: command cannot merely select a spawn.
            common=sum(distance(a,b)<.5 for a,b in zip(left[:6],right[:6]))
            if common>=4:selected=(left,right);break
    routes=[]
    if selected:
        for name,path,command in [('fork_left',selected[0],1),('fork_right',selected[1],3)]:
            routes.append({'id':name,'points':path,'command':command,'kind':'fork','goal_s':path[-1]['s']})
    else:
        for name,command in [('left',1),('right',3)]:
            if name in fallback:
                path=fallback[name];routes.append({'id':'curve_'+name,'points':path,'command':command,'kind':'curve','goal_s':path[-1]['s']})
    for start in waypoints:
        if start.is_junction or start.lane_type!=carla.LaneType.Driving:continue
        path,_=trace(start,'straight',40.)
        if not permitted(path):continue
        if path[-1]['s']<38:continue
        if max(abs(angle(math.radians(p['yaw']-path[0]['yaw']))) for p in path)<.15:
            obstacle=min(path,key=lambda p:abs(p['s']-32))
            routes.append({'id':'clear_straight','points':path,'command':2,'kind':'clear','goal_s':path[-1]['s']})
            routes.append({'id':'blocked_stop','points':path,'command':2,'kind':'blocked',
                           'obstacle_s':obstacle['s'],'goal_s':obstacle['s']-8.})
            break
    if len(routes)<4:raise RuntimeError('cannot find required left/right, clear and blocked cases on this map')
    return {'format':1,'excluded_roads':sorted(excluded),'map':world.get_map().name.split('/')[-1],'cases':routes,
            'scoring':'local route arc + goal pose + corridor + collision; odometry diagnostic only'}
