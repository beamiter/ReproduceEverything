"""Post-hoc geometric field-of-view audit, without rendering or policy changes."""
import argparse,csv,json,math,pathlib
import numpy as np
from identifiability_audit import Sources,write
from recovery_sidecar import rear_reference_offset
from route_scenarios import angle,project


def image_projection(point,camera_matrix,width=64,height=40,fov=90.):
    local=np.linalg.solve(np.asarray(camera_matrix,float),np.r_[point,1.])[:3];forward,right,up=local;focal=width/(2*math.tan(math.radians(fov)/2))
    if forward<=0:return dict(in_frustum=False,behind=True,u=None,v=None,forward=float(forward))
    u=width/2+focal*right/forward;v=height/2-focal*up/forward
    return dict(in_frustum=bool(0<=u<width and 0<=v<height),behind=False,u=float(u),v=float(v),forward=float(forward))


def analyze(root,output):
    root=pathlib.Path(root);output=pathlib.Path(output)
    if output.exists():raise ValueError('new output required')
    src=Sources();catalogs={};rows=[];error=[]
    for r in csv.DictReader((root/'records.csv').open()):
        if r['group']=='TRAIN':continue
        stage=pathlib.Path(r['stage']);ep=int(r['episode']);info,ready,by,previous=src.episode(stage,ep);frame=by[int(r['frame'])]
        if stage not in catalogs:catalogs[stage]=json.loads((stage/'catalog.json').read_text())
        catalog=catalogs[stage];case=next(c for c in catalog['cases'] if c['id']==r['case']);points=case['points'];pose=frame['vehicle_pose'];yaw=math.radians(pose['rotation_deg'][1]);x,y=pose['location'][:2];rear_x=x-1.4*math.cos(yaw);rear_y=y-1.4*math.sin(yaw);_,rear_s,_=project(points,rear_x,rear_y,previous[frame['frame']]);speed=math.hypot(*frame['vehicle_velocity'][:2]);lookahead=max(3.5,1.2*speed);index=min(range(len(points)),key=lambda i:abs(points[i]['s']-min(rear_s+lookahead,points[-1]['s'])));q=points[index];a=points[max(0,index-2)];b=points[min(len(points)-1,index+2)];curvature=angle(math.radians(b['yaw']-a['yaw']))/max(b['s']-a['s'],.1);offset=rear_reference_offset(curvature);qyaw=math.radians(q['yaw']);target=[q['x']-offset*math.sin(qyaw),q['y']+offset*math.cos(qyaw),q['z']];dx,dy=target[0]-rear_x,target[1]-rear_y;raw=catalog['teacher_gain']*math.atan2(2*2.875*math.sin(angle(math.atan2(dy,dx)-yaw)),max(math.hypot(dx,dy),.5))/math.radians(max(w['max_steer_angle'] for w in info['vehicle_physics']['wheels']));error.append(abs(raw-float(r['teacher_raw_steer'])))
        projection=image_projection(target,frame['measurement_camera_pose']['matrix']);visible_s=[]
        for p in points:
            if float(r['s'])<=p['s']<=float(r['s'])+10 and image_projection([p['x'],p['y'],p['z']],frame['measurement_camera_pose']['matrix'])['in_frustum']:visible_s.append(p['s'])
        rows.append(dict(id=int(r['id']),group=r['group'],case=r['case'],kind=r['kind'],episode=ep,step=int(r['step']),teacher_target=target,teacher_target_projection=projection,nearest_forward_route_arc_in_frustum=None if not visible_s else min(visible_s)-float(r['s'])))
    assert max(error)<1e-9;summary=[]
    for group in sorted({r['group'] for r in rows}):
        for kind in ('left','right','straight'):
            selected=[r for r in rows if r['group']==group and r['kind']==kind]
            if selected:summary.append(dict(group=group,kind=kind,frames=len(selected),episodes=len({r['episode'] for r in selected}),teacher_target_in_frustum=sum(r['teacher_target_projection']['in_frustum'] for r in selected),frames_with_any_forward_centerline_point_in_frustum=sum(r['nearest_forward_route_arc_in_frustum'] is not None for r in selected)))
    result=dict(status='posthoc_geometry_audit_not_preregistered_model_comparison',frames=len(rows),target_steering_reconstruction_max_difference=max(error),summary=summary,rows=rows,limits='projects teacher2Dtarget using waypoint groundZ and measuredcamera matrix;frustum inclusion is not visibility through occlusion;outside target does not prove task unobservable because farther road geometry/history can inform control;no camera changes or driving benefit claimed');write(output,result);print(json.dumps(dict(frames=len(rows),target_in_frustum=sum(r['teacher_target_projection']['in_frustum'] for r in rows),steer_reconstruction_max=max(error))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args();analyze(a.root,a.output)
