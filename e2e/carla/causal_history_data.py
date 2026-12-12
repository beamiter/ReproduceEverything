"""Freeze real past-only RGB stacks for an unchanged actual-TRAIN current manifest."""
import argparse,collections,csv,json,math,pathlib,shutil,subprocess
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from experiment_environment import julia_environment_files
from identifiability_audit import Sources,teacher,tensor,input_hash,sha,write
from sidecar import clipped_control
from weather_pair_sidecar import weather_readback_difference
REPO=pathlib.Path(__file__).resolve().parents[2]


def causal_ids(start,current,available):
    if current<start:raise ValueError('current frame precedes explicit reset/readiness boundary')
    ids=[max(start,current-2),max(start,current-1),current]
    if any(i not in available for i in ids):raise ValueError('missing real continuous history; no interpolation or neighboring episode')
    times=[available[i]['image_timestamp'] for i in ids]
    if any(i>current for i in ids) or any(abs((b-a)-.05*(j-i))>1e-5 for i,j,a,b in zip(ids,ids[1:],times,times[1:])):raise ValueError('noncausal or inconsistent native timestamps')
    return ids


def freeze(base,root):
    if root.exists():raise ValueError('new study directory required')
    if shutil.disk_usage(base).free<15*1024**3:raise RuntimeError('15GiB free space gate')
    manifest=base/'carla-multiroad-evidence/study-v3/learning/fresh.csv';rows=list(csv.DictReader(manifest.open()));old=base/'carla-actual-train-support-evidence/run-v1';queries=[r for r in json.loads((old/'records.json').read_text()) if r['role']=='query'];assert len(rows)==512 and len(queries)==40
    root.mkdir(parents=True);p=dict(version='causal_three_frame_v1',status='FROZEN_BEFORE_TRAINING',
        hypothesis='past .10s actualcamera context may improve per-side teachertracking and actualclosedloop,not assumedcause',
        arms=['repeated_current','real_past'],history='[t-2,t-1,t] contiguous .05s oldest-to-current RGB; clamp missing history to first actualframe at explicit episode ready boundary; never warmup/other episode/future',
        input='9 RGBchannels+current actualspeed/8+current navonehot;no truth/teacherstate/previousfutureaction',
        current_train=512,development=40,development_identity='fixed previously used complete-weather DEV queries,not independenttest',
        initialization='same existingfresh4a checkpoint; firstconv kernel repeated3 and divided3,bias/otherweights unchanged;two independent deepcopies;new fresh Adam states',
        parameter_count_each=37826,original_parameter_count=36626,batch=64,lr=.0003,order_seed=1511001,max_updates_each=800,max_shared_optimization_seconds=180,
        loss='original mean(square([1,.2]*(pred-target))),tanh2outputs;bothencoder/actionhead train;no newaugmentation/sampling',
        exposure='exact samecurrent slots/batch order;each sample has3RGBslots, repeated vs real;uniquecontextinformation is intended intervention andreported separately',
        offline_gate=dict(each_side_relative_steer_improvement_at_least=.15,each_side_steer_mae_at_most=.04,each_side_steer_max_at_most=.15,each_side_drive_mae_regression_at_most=.02,obvious_wrong_sign_not_increased=True,wrong_target_abs_gt=.02,wrong_prediction_abs_gt=.05),
        conditional_live=dict(role='usedDEV Town02road17 under completeTown01weather;not futuretest',primary_resets=8,design='two arms xleft/right x2repeats',seed_base=1515101,order_seed=1515000,max_prep_ticks=32,max_main_steps=200,
            gate='only after offlinegate passes. realpast4/4strictgoals and>=2moresuccesses than repeatedcontrol to countcandidate;then andonlythen20ablation/simple resets',
            conditional_extra=20,extras='realpast 4sameconditions x black/frozen/spatialshuffle/speedonly/fixed;eachvisualmode<=1/4 goals andnormal meanroutecompletion>=max(simple)+.20;otherwise no visualclaim',
            rules='teacher onlypreparation,actualpolicy main,allfailedattempts retained,no extraresets;formalphysics/camera/weather14readback;not fullyblindevaluation'),
        max_new_bytes=2147483648,min_free_bytes=16106127360,training_data_resampling=False,new_collection_for_TRAIN=0,heldout=0,pushed=False,uploaded=False)
    write(root/'protocol.json',p);source=Sources();source.track(manifest);source.track(old/'records.json');source.track(old/'lineage.json');weather=json.loads((base/'carla-actual-train-support-evidence/NEXT_SPEED_CONTROL_PROTOCOL.json').read_text())['weather_contract'];source.track(base/'carla-actual-train-support-evidence/NEXT_SPEED_CONTROL_PROTOCOL.json')
    checkpoint=source.track(base/'carla-multiroad-evidence/study-v3/learning/fits/fresh/diagnostic-policy.jls');assert sha(checkpoint)=='4a2fbf6a91af4ae9d772823c9840a92486d99209c0f0223ae9c70cb69d532614'
    metadata=[];records=[];image_sets={};episode_sets={};native_sources={};padding_counts={};label_delta=0.
    def record(stage,ep,frame_id,currentfile,speed,command,labels,role,side,driver,slot):
        nonlocal label_delta
        info,ready,by,previous=source.episode(stage,ep);folder=stage/f'collection/telemetry/episode{ep}';start=ready['ready_frame'];ids=causal_ids(start,frame_id,by);images=[];rawpaths=[];hashes=[]
        for fid in ids:
            f=by[fid];rgb=source.track(folder/f['rgb_file']);raw=source.track(folder/f['raw_file']);pixels=tensor(rgb)
            assert len(raw.read_bytes())==10240 and sha(raw)==f['raw_bgra_sha256'] and sha(rgb)==f['decoded_rgb_sha256']
            assert np.frombuffer(raw.read_bytes(),np.uint8).reshape(40,64,4)[:,:,:3][:,:,::-1].copy().tobytes()==rgb.read_bytes()
            assert f['vehicle_id']==by[frame_id]['vehicle_id'] and f['sensor_id']==by[frame_id]['sensor_id'] and f['frame']==f['world_frame'] and abs(f['image_timestamp']-f['world_elapsed'])<1e-6 and abs(f['world_delta']-.05)<1e-6
            weather_readback_difference(f['weather'],weather);metadata.append(dict(camera=info['actor_camera_attributes'],physics=info['vehicle_physics'],mount=f['nominal_mount'],settings=info['world_settings']))
            images.append(pixels);rawpaths.append(str(rgb));hashes.append(sha(rgb));image_sets.setdefault(role,set()).add(sha(rgb))
        assert source.track(currentfile).read_bytes()==(folder/by[frame_id]['rgb_file']).read_bytes()
        assert abs(float(speed)-by[frame_id]['ground_speed'])<1e-5 and command==2
        catalog=json.loads(source.track(stage/'catalog.json').read_text());case=next(c for c in catalog['cases'] if c['id']==json.loads(source.track(folder/'reset.json').read_text())['case'])
        assert catalog['map']==('Town01' if role=='train' else 'Town02')
        desired=clipped_control(teacher(case,catalog,info,by[frame_id],previous[frame_id]));label_delta=max(label_delta,abs(labels[0]-desired[0]),abs(labels[1]-desired[1]+desired[2]));assert label_delta<1e-6
        episode=str(stage)+':'+str(ep);episode_sets.setdefault(role,set()).add(episode);padding_counts[role]=padding_counts.get(role,0)+sum(fid==start and fid!=frame_id-k for fid,k in zip(ids,(2,1,0)))
        x=np.concatenate(images,axis=2);rec=dict(slot=slot,role=role,side=side,driver=driver,episode=episode,frame=frame_id,start_frame=start,frame_ids=ids,timestamps=[by[i]['image_timestamp'] for i in ids],rgb_files=rawpaths,rgb_sha256=hashes,current_image_sha256=sha(currentfile),current_tensor_sha256=__import__('hashlib').sha256(images[-1].tobytes(order='F')).hexdigest(),history_tensor_sha256=__import__('hashlib').sha256(x.tobytes(order='F')).hexdigest(),speed=float(speed),command=command,steer=labels[0],drive=labels[1]);records.append(rec)
        native_sources[episode]=dict(stage=str(stage),episode=ep,start_frame=start,frames=str(folder/'frames.jsonl'))
        return x
    for role,items in [('train',rows),('development',queries)]:
        images=[];values=[]
        for slot,r in enumerate(items,1):
            if role=='train':
                assert r['role']=='train' and r['map']=='Town01'
                meta=tomli.loads(source.track(pathlib.Path(r['source_dataset'])/'dataset.toml').read_text());assert meta['split']=='train'
                stage=pathlib.Path(r['source_dataset']).parent;ep=int(r['episode'].split(':')[-1]);fid=int(r['source_frame']);labels=[float(r['desired_steer']),float(r['desired_drive'])];side=r['side'];driver=r['driver'];file=pathlib.Path(r['file'])
            else:
                stage=pathlib.Path(r['source_stage']);ep=r['episode'];fid=r['frame'];file=pathlib.Path(r['file']);side=r['side'];driver='teacher';info,ready,by,previous=source.episode(stage,ep);catalog=json.loads((stage/'catalog.json').read_text());case=next(c for c in catalog['cases'] if c['id']==json.loads((stage/f'collection/telemetry/episode{ep}/reset.json').read_text())['case']);desired=clipped_control(teacher(case,catalog,info,by[fid],previous[fid]));labels=[desired[0],desired[1]-desired[2]];assert abs(labels[0]-r['desired_steer'])<1e-9
            image=record(stage,ep,fid,file,r['speed'],int(r.get('command',2)),labels,role,side,driver,slot);images.append(image);values.append([float(r['speed']),2,*labels])
            if role=='train':assert records[-1]['current_tensor_sha256']==r['tensor_sha256']
        packed=np.stack(images,axis=3);(root/(role+'-history.f32')).write_bytes(packed.tobytes(order='F'))
        with (root/(role+'.csv')).open('w') as f:
            fields=['slot','side','driver','episode','speed','command','steer','drive','history_tensor_sha256','current_tensor_sha256'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in records if r['role']==role)
    assert not image_sets['train']&image_sets['development'] and not episode_sets['train']&episode_sets['development']
    normalized=[]
    for m in metadata:
        phys=dict(m['physics']);phys['wheels']=[{k:v for k,v in w.items() if k!='position'} for w in phys['wheels']];normalized.append(dict(m,physics=phys))
    assert all(m==normalized[0] for m in normalized)
    write(root/'records.json',records);write(root/'native-sources.json',native_sources)
    window=dict(roles=[r['role'] for r in records],episodes=[r['episode'] for r in records],slots=[r['slot'] for r in records],frame_ids=[r['frame_ids'] for r in records],timestamps=[r['timestamps'] for r in records],rgb_files=[r['rgb_files'] for r in records])
    (root/'windows.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in window.items())+'\n')
    write(root/'data-proof.json',dict(train_current=512,development_current=40,current_manifest_unchanged=True,actual_native_history=True,history_oldest_to_current=True,no_future_or_cross_episode=True,reset_padding='repeat first ready frame',padded_RGB_slots=padding_counts,unique_RGB_by_role={k:len(v) for k,v in image_sets.items()},episodes_by_role={k:len(v) for k,v in episode_sets.items()},train_DEV_RGB_overlap=0,train_DEV_episode_overlap=0,all_source_camera_weather_physics_equal=True,label_max_delta=label_delta,GT_input_fields=[],model_inputs=['real_rgb_tminus2','real_rgb_tminus1','real_rgb_t','measured_speed_current','navigation_current']))
    generated=[root/n for n in ('protocol.json','records.json','native-sources.json','data-proof.json','train-history.f32','development-history.f32','train.csv','development.csv','windows.toml')];inputs=list(source.files)+generated+[source.track(checkpoint)]
    paths=dict(checkpoint=str(checkpoint),root=str(root),train_count=512,development_count=40,input_paths=list(map(str,inputs)),input_sha256=list(map(sha,inputs)))
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n');sources=[f for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for f in folder.glob(pattern)]+[REPO/'docs/CARLA_CAUSAL_HISTORY.md',*julia_environment_files(REPO/'e2e')]
    write(root/'contract.json',dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),inputs={str(f):sha(f) for f in inputs+[root/'paths.toml']},sources={str(f.relative_to(REPO)):sha(f) for f in sources},heldout=0,pushed=False,uploaded=False));(root/'contract.sha256').write_text(sha(root/'contract.json')+'\n')
    for f in sources:dst=root/'source'/f.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst)
    print((root/'data-proof.json').read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',default='..');p.add_argument('--output',required=True);a=p.parse_args();freeze(pathlib.Path(a.base).resolve(),pathlib.Path(a.output).resolve())
