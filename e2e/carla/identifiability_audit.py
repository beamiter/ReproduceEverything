"""Offline input/teacher-contract audit. No CARLA import, collection or optimization."""
import argparse,ast,collections,csv,hashlib,json,math,pathlib
from types import SimpleNamespace as NS
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from recovery_sidecar import RecoveryEnvironment
from sidecar import clipped_control,bounded_control


def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def csvrows(p):return list(csv.DictReader(p.open()))
def tensor(p):return np.frombuffer(p.read_bytes(),np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)
def input_hash(image,speed,command):
    context=np.zeros(4,np.float32);context[0]=np.float32(speed)/np.float32(8);context[command]=1
    return hashlib.sha256(image.tobytes(order='F')+context.tobytes()).hexdigest()


def teacher(case,manifest,info,frame,previous_s):
    """Call production teacher on recorded truth, exclusively for offline analysis."""
    pose=frame['vehicle_pose'];velocity=frame['vehicle_velocity'];actor=NS(get_transform=lambda:NS(location=NS(x=pose['location'][0],y=pose['location'][1]),rotation=NS(yaw=pose['rotation_deg'][1])),get_velocity=lambda:NS(x=velocity[0],y=velocity[1]))
    env=object.__new__(RecoveryEnvironment);env.case=case;env.previous_s=previous_s;env.teacher_mode=manifest['teacher'];env.teacher_gain=manifest['teacher_gain'];env.teacher_steer_angle=math.radians(max(w['max_steer_angle'] for w in info['vehicle_physics']['wheels']));env.vehicle=NS(id=frame['vehicle_id']);env.last_snapshot=NS(find=lambda _:actor)
    return RecoveryEnvironment.teacher_desired_control(env)


class Sources:
    def __init__(self):self.files=set();self.cache={};self.metadata={}
    def track(self,p):p=pathlib.Path(p).resolve();self.files.add(p);return p
    def episode(self,stage,ep):
        key=(stage,ep)
        if key not in self.cache:
            folder=stage/'collection/telemetry'/f'episode{ep}'
            read=lambda name:json.loads(self.track(folder/name).read_text())
            info=read('episode.json');ready=read('ready.json');frames=list(map(json.loads,self.track(folder/'frames.jsonl').read_text().splitlines()));by={f['frame']:f for f in frames};previous={};s=ready['final']['s']
            for f in frames:
                if f['frame']>=ready['final']['frame']:s=max(s,f['route']['s']);previous[f['frame']]=s
            self.cache[key]=(info,ready,by,previous)
            physical=dict(info['vehicle_physics']);physical['wheels']=[{k:v for k,v in w.items() if k!='position'} for w in physical['wheels']]
            self.metadata[str(folder)]=dict(camera=info['actor_camera_attributes'],physics=physical,settings=info['world_settings'],weather=info['effective_weather'],mounts={json.dumps(f['nominal_mount'],sort_keys=True) for f in frames},warmup=sum(f['phase']=='warmup' for f in frames),ready=ready['ready'],ready_frame=ready['final']['frame'],initial_actual=by[ready['final']['frame']]['applied_before_capture'])
        return self.cache[key]


def freeze(base,output):
    base=pathlib.Path(base).resolve();output=pathlib.Path(output).resolve();assert not (output/'records.csv').exists()
    protocol=output/'protocol.json';plan=json.loads(protocol.read_text());src=Sources();src.track(protocol);repo=pathlib.Path(__file__).resolve().parents[2];records=[];training={};label_errors=[];history_errors=[]
    checkpoints=dict(original12=base/'carla-ready-evidence/center-learning-v2/fits/fresh/diagnostic-policy.jls',control=base/'carla-multiroad-evidence/study-v3/learning/fits/control/diagnostic-policy.jls',fresh=base/'carla-multiroad-evidence/study-v3/learning/fits/fresh/diagnostic-policy.jls')
    manifests=dict(original12=base/'carla-ready-evidence/center-learning-v2/fresh.csv',control=base/'carla-multiroad-evidence/study-v3/learning/control.csv',fresh=base/'carla-multiroad-evidence/study-v3/learning/fresh.csv')
    def record(stage,ep,frame_id,image,speed,command,case,manifest,group,step,reference='',saved=None,observed=None):
        info,ready,by,previous=src.episode(stage,ep);f=by[frame_id];raw=teacher(case,manifest,info,f,previous[frame_id]);desired=clipped_control(raw);pixels=tensor(src.track(image));ih=input_hash(pixels,speed,command)
        assert command==case['command'] and abs(float(speed)-f['ground_speed'])<1e-5
        if saved is not None:
            label_errors.append(max(abs(a-float(saved['raw_'+k])) for a,k in zip(raw,('steer','throttle','brake'))));label_errors.append(max(abs(a-float(saved['desired_'+k])) for a,k in zip(desired,('steer','throttle','brake'))));history_errors.append(abs(float(saved['previous_actual'])-f['applied_before_capture'][0]))
        if observed is not None:
            assert ih==observed['policy_input_sha256'];file=src.track(stage/'collection'/observed['input_file']);assert file.read_bytes()==pixels.tobytes(order='F')
        r=dict(id=len(records)+1,group=group,reference=reference,stage=str(stage),episode=ep,case=case['id'],kind=case['road_kind'],map=manifest['map'],road=case.get('road',13),command=command,step=step,frame=frame_id,file=str(image),image_sha256=hashlib.sha256(pixels.tobytes(order='F')).hexdigest(),input_sha256=ih,speed=float(speed),s=f['route']['s'],cte=f['route']['signed_cte'],heading=f['route']['signed_heading'],previous_actual=f['applied_before_capture'][0],desired_steer=desired[0],desired_drive=desired[1]-desired[2],teacher_raw_steer=raw[0],teacher_limited_steer=bounded_control(raw,f['applied_before_capture'][0],.05)[0],online_steer='' if observed is None else observed['raw_steer'],online_drive='' if observed is None else observed['raw_drive'],nominal_probe_s=case['probe_spawn_s'],target_offset=case['target_offset_m'],counterfactual=int(group.startswith('teacher_') and step<=3))
        records.append(r);return r
    dataset_cache={}
    for model,path in manifests.items():
        for row in csvrows(src.track(path)):
            assert row['role']=='train';key=(row['file'],str(np.float32(row['speed'])))
            if key in training:
                r=training[key];assert abs(r['desired_steer']-float(row['desired_steer']))<1e-5;r['reference']+='|'+model;continue
            data=pathlib.Path(row['source_dataset']);stage=data.parent
            if data not in dataset_cache:
                meta=tomli.loads(src.track(data/'dataset.toml').read_text());catalog=json.loads(src.track(stage/'catalog.json').read_text());controls={x['file']:x for x in csvrows(src.track(data/'control.csv'))};frames={x['file']:x for x in csvrows(src.track(data/'frames.csv'))};dataset_cache[data]=(meta,catalog,controls,frames)
            meta,catalog,controls,frames=dataset_cache[data];f=frames[pathlib.Path(row['file']).name];ep=int(f['episode']);case=next(c for c in catalog['cases'] if c['id']==meta['scenario_ids'][ep-1]);r=record(stage,ep,int(row['source_frame']),pathlib.Path(row['file']),row['speed'],int(row['command']),case,catalog,'TRAIN',0,reference=model,saved=controls[f['file']]);assert abs(r['desired_steer']-float(row['desired_steer']))<1e-5 and abs(r['desired_drive']-float(row['desired_drive']))<1e-5 and r['image_sha256']==row['tensor_sha256'];training[key]=r
    teachers=dict(teacher_old=base/'carla-ready-evidence/center-train-v3',teacher_new=base/'carla-multiroad-evidence/study-v2/teacher-train',teacher_DEV=base/'carla-multiroad-evidence/study-v2/teacher-development')
    policies=dict(old_success_DEV=base/'carla-ready-evidence/center-learning-v2/screen-fresh',control_DEV=base/'carla-multiroad-evidence/study-v3/learning/screen-control',fresh_DEV=base/'carla-multiroad-evidence/study-v3/learning/screen-fresh')
    catalog_summary={}
    for group,stage in {**teachers,**policies}.items():
        catalog=json.loads(src.track(stage/'catalog.json').read_text());cases={c['id']:c for c in catalog['cases']};catalog_summary[group]=[dict(case=c['id'],command=c['command'],kind=c['road_kind'],lane=c['lane'],junction_points=sum(p['junction'] for p in c['points']),goal_s=c['goal_s'],teacher=catalog['teacher'],gain=catalog['teacher_gain']) for c in cases.values()]
        if group in teachers:
            meta=tomli.loads(src.track(stage/'collection/dataset.toml').read_text());frames=csvrows(src.track(stage/'collection/frames.csv'));controls={x['file']:x for x in csvrows(src.track(stage/'collection/control.csv'))};counter=collections.Counter()
            for f in frames:
                ep=int(f['episode']);counter[ep]+=1
                if counter[ep]>10:continue
                case=cases[meta['scenario_ids'][ep-1]];record(stage,ep,int(f['source_frame']),stage/'collection'/f['file'],f['speed'],case['command'],case,catalog,group,counter[ep],saved=controls[f['file']])
        else:
            for f in csvrows(src.track(stage/'collection/trace.csv')):
                if int(f['step'])>10:continue
                assert f['mode']=='normal';ep=int(f['episode']);_,_,by,_=src.episode(stage,ep);native=by[int(f['source_frame'])];record(stage,ep,int(f['source_frame']),stage/f'collection/telemetry/episode{ep}'/native['rgb_file'],f['speed'],int(f['command']),cases[f['case']],catalog,group,int(f['step']),observed=f)
    assert len(records)<=plan['max_records'] and max(label_errors)<1e-5 and max(history_errors)<1e-6
    columns=list(records[0]);file=output/'records.csv'
    with file.open('w') as f:w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(records)
    metadata=src.metadata
    for v in metadata.values():v['mounts']=sorted(v['mounts'])
    write(output/'metadata.json',metadata);write(output/'catalog-summary.json',catalog_summary)
    src.track(file);src.track(output/'metadata.json');src.track(output/'catalog-summary.json')
    for p in checkpoints.values():src.track(p)
    sources=[repo/'e2e/visual_policy.jl',repo/'e2e/run_carla_identifiability.jl',pathlib.Path(__file__),repo/'e2e/carla/recovery_sidecar.py',repo/'e2e/carla/route_scenarios.py',repo/'e2e/carla/sidecar.py']
    inputs={str(p):sha(p) for p in sorted(src.files)};write(output/'contract.json',dict(protocol_sha256=sha(protocol),inputs=inputs,sources={str(p):sha(p) for p in sources},records=len(records),reference_unique={m:sum(m in r['reference'].split('|') for r in records) for m in manifests},label_max_difference=max(label_errors),initial_history_max_difference=max(history_errors),models={k:str(v) for k,v in checkpoints.items()},no_optimization=True,no_CARLA=True))
    (output/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in dict(records=str(file),model_names=list(checkpoints),model_paths=list(map(str,checkpoints.values())),input_paths=list(inputs),input_sha256=list(inputs.values())).items())+'\n')
    print(json.dumps(dict(records=len(records),validated_label_max_difference=max(label_errors),groups=dict(collections.Counter(r['group'] for r in records)))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True);p.add_argument('--output',required=True);a=p.parse_args();freeze(a.base,a.output)
