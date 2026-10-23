#!/usr/bin/env python3
"""Freeze equal-size TRAIN pools and a paired bounded center-driving learning study."""
import argparse,collections,copy,csv,hashlib,json,pathlib,random,shutil,subprocess,sys,os
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from state_probe_experiment import REPO,digest,write_json


def uniform_episode_sample(rows,per_side=256):
    selected=[]
    for side in ('left','right'):
        groups=collections.defaultdict(list)
        for r in rows:
            if r['side']==side:groups[r['episode']].append(r)
        if not groups:raise ValueError('missing side')
        for j,episode in enumerate(sorted(groups)):
            pool=sorted(groups[episode],key=lambda r:int(r['source_frame']));count=per_side//len(groups)+int(j<per_side%len(groups))
            if count>len(pool):raise ValueError('not enough unique frames in episode;no repeats')
            indices=[round(i*(len(pool)-1)/(count-1)) for i in range(count)] if count>1 else [len(pool)//2]
            if len(set(indices))!=count:raise ValueError('sampling duplicated frames')
            selected.extend(pool[i] for i in indices)
    return selected


def future_catalog(original,offsets,prefix):
    out=copy.deepcopy(original);out['cases']=[]
    for side in ('left','right'):
        base=next(c for c in original['cases'] if c['road_kind']==side and c['id'].endswith('_center'))
        for letter,offset in zip('abc',offsets):
            out['cases'].append(dict(copy.deepcopy(base),id=prefix+'_'+side+'_'+letter,initial_offset_m=0.,initial_yaw_deg=0.,target_offset_m=offset,target_yaw_deg=0.,probe_spawn_s=3.5,bounded_landing=True,probe_stage='early',probe_heading='negative',readiness_profile='center',side=side,condition=letter))
    return out


def freeze(root,teacher,inventory,old_data,development,policy,road,checkpoint,julia):
    if not json.loads((teacher.parent/'analysis.json').read_text())['accepted']:raise ValueError('all-six teacher quality required')
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('empty new study output required')
    old=[dict(r,source_dataset=str(old_data),target_frame=str(int(r['source_frame'])+1)) for r in csv.DictReader(inventory.open()) if r['source_family']=='old_teacher' and r['driver']=='teacher' and r['role']=='train']
    if any(pathlib.Path(r['file']).parent!=old_data for r in old):raise ValueError('unexpected old source')
    meta=tomli.loads((teacher/'dataset.toml').read_text());native_catalog={c['id']:c for c in json.loads((teacher.parent/'catalog.json').read_text())['cases']};fresh=[]
    frames=list(csv.DictReader((teacher/'frames.csv').open()));controls=list(csv.DictReader((teacher/'control.csv').open()));native_cache={}
    for i,(f,c) in enumerate(zip(frames,controls),1):
        ep=int(f['episode']);case=meta['scenario_ids'][ep-1];d=teacher.parent/'collection/telemetry'/('episode'+str(ep));source=int(f['source_frame'])
        # Cache native episode metadata once, never use development geometry to choose samples.
        if ep not in native_cache:native_cache[ep]={r['frame']:r for r in map(json.loads,(d/'frames.jsonl').read_text().splitlines())}
        state=native_cache[ep][source]['route']
        fresh.append(dict(index=str(i),side=native_catalog[case]['side'],driver='teacher',episode='center_v3:'+str(ep),case=case,role='train',file=str(teacher/f['file']),tensor_sha256=c['source_sha256'],speed=f['speed'],desired_steer=c['desired_steer'],desired_drive=str(float(c['desired_throttle'])-float(c['desired_brake'])),progress=str(state['s']),cte=str(state['signed_cte']),heading=str(state['signed_heading']),command=str(meta['episode_commands'][ep-1]),source_frame=f['source_frame'],target_frame=f['target_frame'],source_dataset=str(teacher)))
    pools={'control':uniform_episode_sample(old),'fresh':uniform_episode_sample(fresh)}
    devrows=list(csv.DictReader(development.open()));devhashes={r['tensor_sha256'] for r in devrows};dev_episodes={r['episode'] for r in devrows};old_policy=json.loads((policy/'native-analysis.json').read_text())['episodes']
    for e in old_policy:
        d=policy/'collection/telemetry'/('episode'+str(e['episode']))
        for f in map(json.loads,(d/'frames.jsonl').read_text().splitlines()):
            rgb=(d/f['rgb_file']).read_bytes();tensor=(np.frombuffer(rgb,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F');devhashes.add(hashlib.sha256(tensor).hexdigest())
    columns=['index','side','driver','episode','case','role','file','tensor_sha256','speed','desired_steer','desired_drive','progress','cte','heading','command','source_frame','target_frame','source_dataset'];stats={};inputs=[]
    for arm,rows in pools.items():
        if len(rows)!=512 or len({r['tensor_sha256'] for r in rows})!=512:raise ValueError('512unique RGB required')
        if {r['tensor_sha256'] for r in rows}&devhashes or {r['episode'] for r in rows}&dev_episodes:raise ValueError('used development overlap')
        for r in rows:
            raw=pathlib.Path(r['file']).read_bytes();tensor=(np.frombuffer(raw,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F')
            if hashlib.sha256(tensor).hexdigest()!=r['tensor_sha256']:raise ValueError('TRAIN tensor hash changed')
            inputs.append(pathlib.Path(r['file']))
        file=root/(arm+'.csv')
        with file.open('w') as stream:w=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)
        inputs.append(file);stats[arm]=dict(unique_images=512,episodes=len({r['episode'] for r in rows}),side_counts=dict(collections.Counter(r['side'] for r in rows)),negative_targets=sum(float(r['desired_steer'])<-.02 for r in rows),positive_targets=sum(float(r['desired_steer'])>.02 for r in rows),mean_speed=float(np.mean([float(r['speed']) for r in rows])))
    original=json.loads((road/'train-catalog.json').read_text());dev=future_catalog(original,[-.075,.025,.075],'center_dev');test=future_catalog(original,[-.12,-.04,.08],'center_test');write_json(root/'development-catalog.json',dev);write_json(root/'test-catalog.json',test)
    future=dict(development=dict(catalog=str(root/'development-catalog.json'),seeds=list(range(1006101,1006107)),order_seed=1006100,modes=['normal'],max_resets_per_arm=6,main_steps=200,gate='6/6normal strict goals,no safety events;select fresh ifpass elsecontrolifpass elseSTOP,no tuning'),visual_validation=dict(modes=['normal','black','frozen','shuffle','speed_only','fixed'],max_resets=36,gate='normal6/6,eachside meancompletion>=maxsimple+.20,and eachvisualablation<=1/3success eachside'),new_frozen_test=dict(catalog=str(root/'test-catalog.json'),case_seeds=list(range(1007101,1007113)),repeats=2,modes=['normal','black','frozen','shuffle','speed_only','fixed'],max_resets=72,gate='onlyafter development+visualgates;freeze selectedweights/code;normal12/12strictgoals,no test-led tuning',old_heldouts_used=False))
    write_json(root/'future-evaluation.json',future)
    inputs+= [checkpoint,inventory,development,teacher.parent/'analysis.json',teacher/'dataset.toml',teacher/'frames.csv',teacher/'control.csv',old_data/'dataset.toml',old_data/'frames.csv',old_data/'control.csv',root/'development-catalog.json',root/'test-catalog.json',root/'future-evaluation.json']
    paths=dict(old_data=str(old_data),fresh_data=str(teacher),checkpoint=str(checkpoint),control_manifest=str(root/'control.csv'),fresh_manifest=str(root/'fresh.csv'),input_paths=list(map(str,inputs)),input_sha256=[digest(p) for p in inputs]);(root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_CENTER_LEARNING.md']
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),hypothesis='clean center-teacher pool vs old legal teacher pool under matched compute may improve actual center driving;not single-cause attribution',
        arms=stats,initialization='same frozen new_six weights,fresh independent Adam states,no claim of original optimizer restoration',checkpoint=str(checkpoint),
        architecture='unchanged rawRGB CNN+speed/nav;allCNN parameters trained',loss='unchanged .5steerMSE+.02driveMSE,staticdesired targets',optimizer='Flux.Adam',lr=.0003,batchsize=64,order_seed=1006001,
        max_updates_per_arm=800,max_shared_optimization_seconds=180,paired_updates=True,planned_epochs=100,exposure_per_arm_if800=51200,augmentation=False,
        selection='side256/256,uniform temporal coverage across all TRAIN episode groups,no label/error selection;control4episodes,fresh6',
        isolation='no selected RGB or episode overlap with old used96DEV or24policyDEV;future DEV/TEST definitions frozen before training;old heldouts unread',
        confounds='data replacement also changes weather/speed/state/episode distributions and teacher cohort quality;no unique causal coverage claim',future=future,julia=julia,
        max_wall_seconds=600,max_new_bytes=2147483648,min_free_bytes=16106127360,published=False,uploaded=False,inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',contract);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print(json.dumps(dict(frozen=True,arms=stats,max_updates_per_arm=800,shared_seconds=180,development_and_test_predefined=True)),flush=True)


def train(root):
    plan=json.loads((root/'contract.json').read_text());assert digest(root/'contract.json')==(root/'contract.sha256').read_text().strip()
    if (root/'fits').exists():raise ValueError('fits exist;no repeated training')
    for p,h in plan['inputs'].items():assert digest(p)==h,p
    for p,h in plan['sources'].items():assert digest(REPO/p)==h,p
    env=dict(os.environ,JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',JULIA_DEPOT_PATH='/tmp/juliafun-depot:/home/ubuntu/.julia',JULIA_PKG_OFFLINE='true')
    with (root/'training.log').open('w') as log:r=subprocess.run([plan['julia'],'--startup-file=no','--project=e2e','e2e/run_carla_center_fit.jl','--plan',str(root/'paths.toml'),'--output',str(root/'fits')],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    write_json(root/'training-outcome.json',dict(exit=r.returncode,retried=False))
    if r.returncode:raise RuntimeError('bounded paired training failed;no retry')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['freeze','train']);p.add_argument('--output',required=True)
    for k in ('teacher','inventory','old-data','development','policy','road','checkpoint','julia'):p.add_argument('--'+k)
    a=p.parse_args();root=pathlib.Path(a.output).resolve()
    if a.action=='freeze':
        freeze(root,*[pathlib.Path(getattr(a,k)).resolve() for k in ('teacher','inventory','old_data','development','policy','road','checkpoint')],a.julia)
    else:train(root)
