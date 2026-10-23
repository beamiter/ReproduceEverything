"""Read-only steering forensics. Candidate actions are never physically executed."""
import argparse,csv,json,math,pathlib,statistics,collections
import numpy as np
from scale_data import digest
from route_scenarios import angle,project
from recovery_sidecar import rear_reference_offset

def read(p):
    with pathlib.Path(p).open() as f:return list(csv.DictReader(f))
def wrong(target,pred,target_threshold=.02,pred_margin=0.):
    return abs(float(target))>target_threshold and abs(float(pred))>pred_margin and float(target)*float(pred)<0
def distribution(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),min=float(a.min()),q25=float(np.quantile(a,.25)),median=float(np.median(a)),mean=float(a.mean()),q75=float(np.quantile(a,.75)),max=float(a.max())) if len(a) else dict(n=0)

def runs(rows):
    """Flags only join within one episode and consecutive source frames."""
    result=[];current=[]
    for row in sorted(rows,key=lambda x:(x['episode'],int(x['source_frame']))):
        active=wrong(row['target_steer'],row['raw_steer'])
        adjacent=bool(current) and row['episode']==current[-1]['episode'] and int(row['source_frame'])==int(current[-1]['source_frame'])+1
        if current and (not active or not adjacent):result.append(current);current=[]
        if active:current.append(row)
    if current:result.append(current)
    return [dict(episode=g[0]['episode'],start_frame=int(g[0]['source_frame']),end_frame=int(g[-1]['source_frame']),frames=len(g),duration_nominal_seconds=.05*len(g),duration_caveat='fixed dt from collection contract; old raw timestamps unavailable',max_abs_pred=max(abs(float(x['raw_steer'])) for x in g),max_abs_target=max(abs(float(x['target_steer'])) for x in g)) for g in result]

def pursuit_geometry(points,row,speed):
    """Reconstruct planar pose from stored projection; not measured3D or physics."""
    s=float(row['route_s']);cte=float(row['cte']);head=float(row['heading'])
    a,b=min(zip(points,points[1:]),key=lambda ab:abs((ab[0]['s']+ab[1]['s'])/2-s))
    t=(s-a['s'])/(b['s']-a['s']);theta=math.atan2(b['y']-a['y'],b['x']-a['x'])
    x=a['x']+t*(b['x']-a['x'])-cte*math.sin(theta);y=a['y']+t*(b['y']-a['y'])+cte*math.cos(theta);yaw=theta+head
    rear_x=x-1.4*math.cos(yaw);rear_y=y-1.4*math.sin(yaw);_,rear_s,_=project(points,rear_x,rear_y,s)
    lookahead=max(3.5,1.2*speed);index=min(range(len(points)),key=lambda i:abs(points[i]['s']-min(rear_s+lookahead,points[-1]['s'])))
    target=points[index];pa=points[max(0,index-2)];pb=points[min(len(points)-1,index+2)];curvature=angle(math.radians(pb['yaw']-pa['yaw']))/max(pb['s']-pa['s'],.1)
    offset=rear_reference_offset(curvature);ty=math.radians(target['yaw']);dx=target['x']-offset*math.sin(ty)-rear_x;dy=target['y']+offset*math.cos(ty)-rear_y
    error=angle(math.atan2(dy,dx)-yaw);numerator=math.atan2(2*2.875*math.sin(error),max(math.hypot(dx,dy),.5));raw=float(row['raw_steer'])
    return dict(reconstructed_x=x,reconstructed_y=y,reconstructed_yaw=yaw,segment_fraction=t,reference_curvature=curvature,target_bearing_error=error,pursuit_numerator=numerator,pursuit_sign_matches_raw=numerator*raw>0 if abs(raw)>.02 else None,implied_max_steer_angle_rad=1.2*numerator/raw if abs(raw)>.02 else None,geometry_caveat='projection-derived2D; wheel max angle not logged; no causal action intervention')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','stage','control','road-catalog','predictions','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();root=pathlib.Path(a.output).resolve()
    if root.exists() and any(root.iterdir()):p.error('output must be empty')
    root.mkdir(parents=True);manifest=pathlib.Path(a.manifest);stage=pathlib.Path(a.stage);control=pathlib.Path(a.control);preds=pathlib.Path(a.predictions)
    plan=json.loads((manifest/'contract.json').read_text())
    for path,expected in plan['inputs'].items():assert digest(path)==expected,path
    for name,expected in plan['manifests'].items():assert digest(manifest/name)==expected,name
    full=read(manifest/'full106.csv');selected=read(manifest/'selected48.csv');chosen={r['index'] for r in selected};assert len(chosen)==48
    data=control/'run-v1/dagger-data';controls=read(data/'control.csv');teacher_n=len(read(control/'run-v1/teacher-data/control.csv'));actual={str(teacher_n+i+1):x for i,x in enumerate(controls)}
    byframe={(x['episode'],int(x['source_frame'])):x for x in controls};catalog=json.loads(pathlib.Path(a.road_catalog).read_text());casepoints={x['id']:x['points'] for x in catalog['cases']}
    result={'models':{},'source_roles':{'driver':'old road model-1 actually executed original dataset actions','old_two':'prior diagnostic candidate replay only','new_twelve':'new diagnostic candidate replay only'},'selected_cases':48,'full_frames':106,'fits':0,'carla':0,'heldout':0,'geometry':{},'coverage':{}}
    geometry={}
    for x in full:
        c=actual[x['index']];geometry[x['index']]=pursuit_geometry(casepoints[x['case']],c,float(x['speed']))
    for side in ('left','right'):
        g=[geometry[x['index']] for x in full if x['side']==side and abs(float(actual[x['index']]['raw_steer']))>.02]
        result['geometry'][side]=dict(qualified_frames=len(g),sign_matches=sum(x['pursuit_sign_matches_raw'] for x in g),implied_wheel_scale=distribution([x['implied_max_steer_angle_rad'] for x in g]),caveat='algebraic consistency conditional on reconstructed2D,not physical optimality')
    cases=[]
    for arm in ('old_two','new_twelve'):
        predictions=read(preds/arm/'predictions.csv');lookup={r['index']:r for r in predictions};assert len(predictions)==106
        context=read(preds/arm/'counterfactual.csv');neighbors=read(preds/arm/'neighbors.csv');train=read(stage/'run-v1/selection'/(arm+'.csv'));details={}
        for side in ('left','right'):
            pool=[r for r in predictions if r['side']==side];sparse=[r for r in pool if r['index'] in chosen]
            grids=[]
            for threshold in plan['target_thresholds']:
                for margin in plan['prediction_margins']:
                    grids.append(dict(target_threshold=threshold,pred_margin=margin,wrong=sum(wrong(r['target_steer'],r['raw_steer'],threshold,margin) for r in sparse),denominator=len(sparse)))
            default=[r for r in sparse if wrong(r['target_steer'],r['raw_steer'])]
            details[side]=dict(selected_wrong=len(default),denominator=24,qualified_targets=sum(abs(float(r['target_steer']))>.02 for r in sparse),wrong_pred_magnitude=distribution([abs(float(r['raw_steer'])) for r in default]),wrong_target_magnitude=distribution([abs(float(r['target_steer'])) for r in default]),wrong_near_zero_pred_le_02=sum(abs(float(r['raw_steer']))<=.02 for r in default),threshold_grid=grids,full_wrong_runs=runs(pool),selected_is_sparse_not_independent=True)
            for key,group in [('TRAIN_all',[r for r in train if r['side']==side]),('TRAIN_learner',[r for r in train if r['side']==side and r['driver']=='learner']),('DEV48selected',[r for r in full if r['side']==side and r['index'] in chosen])]:
                result['coverage'][arm+'/'+side+'/'+key]={k:distribution([float(r[k]) for r in group]) for k in ('desired_steer','speed','cte','heading','progress')}
                result['coverage'][arm+'/'+side+'/'+key]['target_signs']={'negative':sum(float(r['desired_steer'])<-.02 for r in group),'near_zero':sum(abs(float(r['desired_steer']))<=.02 for r in group),'positive':sum(float(r['desired_steer'])>.02 for r in group)}
            for pr in sparse:
                c=actual[pr['index']];ep=c['episode'];frame=int(c['source_frame']);nxt=byframe.get((ep,frame+1));prev=byframe.get((ep,frame-1));nn=[x for x in neighbors if x['index']==pr['index']]
                case=dict(pr,model=arm,rgb_file=next(x['file'] for x in selected if x['index']==pr['index']),rgb_tensor_sha256=next(x['tensor_sha256'] for x in selected if x['index']==pr['index']),teacher_raw=c['raw_steer'],teacher_desired=c['desired_steer'],teacher_recommended=c['recommended_steer'],actual_driver_requested=c['requested_steer'],actual_driver_executed=c['executed_steer'],cte=c['cte'],heading=c['heading'],progress=c['route_s'],previous_source_cte=prev['cte'] if prev else None,next_source_cte=nxt['cte'] if nxt else None,next_source_heading=nxt['heading'] if nxt else None,response_driver='original road learner,NOT this candidate',timestamp_status='old raw timestamps not stored; adjacent source frames only',wrong=wrong(pr['target_steer'],pr['raw_steer']),geometry=geometry[pr['index']],neighbors=nn)
                cases.append(case)
            sensitivity=[]
            for speedmode in ('actual','zero','onehalf','three'):
                for command in ('1','2','3'):
                    cf=[x for x in context if x['side']==side and x['index'] in chosen and x['speed_mode']==speedmode and x['command']==command];assert len(cf)==24
                    sensitivity.append(dict(speed_mode=speedmode,command=int(command),mean_abs_steer_delta=statistics.mean(abs(float(x['steer'])-float(lookup[x['index']]['raw_steer'])) for x in cf),max_abs_steer_delta=max(abs(float(x['steer'])-float(lookup[x['index']]['raw_steer'])) for x in cf),wrong=sum(wrong(lookup[x['index']]['target_steer'],x['steer']) for x in cf),unobserved_navigation=int(command)!=2,unobserved_moving_speed=speedmode=='zero',causal_claim=False))
            details[side]['context_sensitivity']=sensitivity
            ng={}
            for flag in (False,True):
                ids={r['index'] for r in sparse if wrong(r['target_steer'],r['raw_steer'])==flag}
                for scope in ('all','learner'):
                    for metric in ('pixel_rms','encoder_l2'):
                        group=[x for x in neighbors if x['index'] in ids and x['scope']==scope and x['metric']==metric]
                        ng[str(flag)+'/'+scope+'/'+metric]=dict(distance=distribution([float(x['distance']) for x in group]),opposite_neighbor_target_sign=sum(float(x['train_target'])*float(lookup[x['index']]['target_steer'])<0 for x in group),not_identical_inputs=True)
            details[side]['nearest_groups']=ng
        result['models'][arm]=details
    assert [result['models'][m]['right']['selected_wrong'] for m in ('old_two','new_twelve')]==[18,20]
    result['transitions']={}
    for side in ('left','right'):
        old={x['index']:x for x in cases if x['model']=='old_two' and x['side']==side};new={x['index']:x for x in cases if x['model']=='new_twelve' and x['side']==side}
        result['transitions'][side]={key:[i for i,x in old.items() if x['wrong']==before and new[i]['wrong']==after] for key,before,after in [('both_wrong',True,True),('newly_wrong',False,True),('fixed',True,False),('both_correct',False,False)]}
    result['missing_selected_next_response']=sum(x['next_source_cte'] is None for x in cases)//2
    result['coordinate_sources']=['https://carla.readthedocs.io/en/0.9.16/ref_sensors/','https://carla.readthedocs.io/en/0.9.16/python_api/']
    result['causal_limitations']=['candidate outputs never executed in these episodes','2D reconstructed pursuit is not observed full3D or physical action intervention','navigation1/3 and zero speed counterfactuals can be out of support','nearest images/features are approximate,not identical inputs','two source episodes and sparse selected frames are not independent events']
    (root/'cases.json').write_text(json.dumps(cases,indent=2)+'\n');(root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'counts':{k:{s:v[s]['selected_wrong'] for s in ('left','right')} for k,v in result['models'].items()},'geometry':result['geometry'],'transitions':result['transitions'],'missing_next':result['missing_selected_next_response']},indent=2))
if __name__=='__main__':main()
