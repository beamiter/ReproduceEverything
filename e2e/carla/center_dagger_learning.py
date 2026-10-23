#!/usr/bin/env python3
"""Freeze one equal-exposure teacher vs learner-state TRAIN replacement study."""
import argparse,collections,csv,hashlib,json,pathlib,shutil,subprocess
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from center_learning_experiment import uniform_episode_sample,train
from state_probe_experiment import REPO,digest,write_json


def paired_slots(teacher,learner):
    """384 shared +128 replacement slots; no target/error-dependent selection."""
    common=uniform_episode_sample(teacher,192);selected={r['tensor_sha256'] for r in common}
    old=uniform_episode_sample([r for r in teacher if r['tensor_sha256'] not in selected],64)
    new=uniform_episode_sample(learner,64)
    control=[];fresh=[]
    for side in ('left','right'):
        shared=[r for r in common if r['side']==side]
        control+=shared+[r for r in old if r['side']==side]
        fresh+=shared+[r for r in new if r['side']==side]
    if len(control)!=512 or len(fresh)!=512:raise ValueError('fixed512 count')
    for rows in (control,fresh):
        if len({r['tensor_sha256'] for r in rows})!=512:raise ValueError('unique RGB required')
    if len({r['tensor_sha256'] for r in control}&{r['tensor_sha256'] for r in fresh})!=384:raise ValueError('only384 shared inputs required')
    return control,fresh


def freeze(root,previous,dagger,development):
    analysis=json.loads((dagger/'native-analysis.json').read_text());replay=tomli.loads((dagger/'replay/proof.toml').read_text());assert analysis['accepted'] and replay['parameters_unchanged'] and replay['all_actual_input_hashes_match']
    assert replay['samples']==analysis['counts']['source_observations']
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('new empty study required')
    teacher=list(csv.DictReader((previous/'fresh.csv').open()));teacher_data=pathlib.Path(teacher[0]['source_dataset']);meta=tomli.loads((dagger/'collection/dataset.toml').read_text());teacher_n=tomli.loads((teacher_data/'dataset.toml').read_text())['samples']
    frames=list(csv.DictReader((dagger/'collection/frames.csv').open()));controls=list(csv.DictReader((dagger/'collection/control.csv').open()));catalog={c['id']:c for c in json.loads((dagger/'catalog.json').read_text())['cases']};native={};learner=[]
    for i,(f,c) in enumerate(zip(frames,controls),1):
        ep=int(f['episode']);case=meta['scenario_ids'][ep-1]
        if ep not in native:native[ep]={x['frame']:x for x in map(json.loads,(dagger/'collection/telemetry'/f'episode{ep}'/'frames.jsonl').read_text().splitlines())}
        state=native[ep][int(f['source_frame'])]['route']
        learner.append(dict(index=str(teacher_n+i),side=catalog[case]['side'],driver='learner',episode='center_dagger_v1:'+str(ep),case=case,role='train',file=str(dagger/'collection'/f['file']),tensor_sha256=c['source_sha256'],speed=f['speed'],desired_steer=c['desired_steer'],desired_drive=str(float(c['desired_throttle'])-float(c['desired_brake'])),progress=str(state['s']),cte=str(state['signed_cte']),heading=str(state['signed_heading']),command=str(meta['episode_commands'][ep-1]),source_frame=f['source_frame'],target_frame=f['target_frame'],source_dataset=str(dagger/'collection')))
    control,fresh=paired_slots(teacher,learner);pools=dict(control=control,fresh=fresh)
    dev=list(csv.DictReader(development.open()));devhashes={r['tensor_sha256'] for r in dev};dev_episodes={r['episode'] for r in dev}
    # These are already-used development inputs, never heldout pixels.
    for arm in ('control','fresh'):
        for path in (previous/('screen-'+arm)/'collection/telemetry').glob('episode*/frames.jsonl'):
            for f in map(json.loads,path.read_text().splitlines()):
                raw=(path.parent/f['rgb_file']).read_bytes();tensor=(np.frombuffer(raw,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F');devhashes.add(hashlib.sha256(tensor).hexdigest())
    inputs=[previous/'fresh.csv',previous/'selection.json',previous/'future-evaluation.json',dagger/'contract.json',dagger/'native-analysis.json',dagger/'native-extra-certificate.json',dagger/'replay/proof.toml',development];stats={}
    for arm,rows in pools.items():
        if {r['tensor_sha256'] for r in rows}&devhashes or {r['episode'] for r in rows}&dev_episodes:raise ValueError('development overlap')
        for r in rows:
            rgb=pathlib.Path(r['file']);tensor=(np.frombuffer(rgb.read_bytes(),np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F')
            if hashlib.sha256(tensor).hexdigest()!=r['tensor_sha256']:raise ValueError('TRAIN source changed')
            inputs.append(rgb)
        file=root/(arm+'.csv')
        with file.open('w') as stream:w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        inputs.append(file);stats[arm]=dict(unique_images=len(rows),episodes=len({r['episode'] for r in rows}),side_counts=dict(collections.Counter(r['side'] for r in rows)),driver_counts=dict(collections.Counter(r['driver'] for r in rows)),mean_speed=float(np.mean([float(r['speed']) for r in rows])),max_abs_cte=max(abs(float(r['cte'])) for r in rows),max_abs_heading=max(abs(float(r['heading'])) for r in rows))
    checkpoint=previous/'fits/fresh/diagnostic-policy.jls';expected=json.loads((dagger/'contract.json').read_text())['inputs'][str(checkpoint)];assert digest(checkpoint)==expected
    future=json.loads((previous/'future-evaluation.json').read_text())
    for filename in ('development-catalog.json','test-catalog.json'):shutil.copy2(previous/filename,root/filename);inputs.append(root/filename)
    future['development']['catalog']=str(root/'development-catalog.json');future['new_frozen_test']['catalog']=str(root/'test-catalog.json');future['development']['identity']='already used adaptive development conditions;not blind test'
    future['original_pretraining_definition_sha256']=digest(previous/'future-evaluation.json');write_json(root/'future-evaluation.json',future);inputs+=[root/'future-evaluation.json',checkpoint]
    for dataset in (teacher_data,dagger/'collection'):
        inputs += [dataset/name for name in ('dataset.toml','frames.csv','control.csv')]
    inputs=list(dict.fromkeys(inputs))
    paths=dict(old_data=str(teacher_data),fresh_data=[str(teacher_data),str(dagger/'collection')],checkpoint=str(checkpoint),control_manifest=str(root/'control.csv'),fresh_manifest=str(root/'fresh.csv'),order_seed=1009001,input_paths=list(map(str,inputs)),input_sha256=[digest(p) for p in inputs]);(root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_CENTER_DAGGER_LEARNING.md']
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),version='center_dagger_learning_v1',hypothesis='128 learner-state desired-target examples replacing128teacher examples atfixed512 may improve accumulated curve tracking errors',
        arms=stats,common_unique_images=384,changed_slots_per_arm=128,learning_inputs='RGB,measured speed,command2 only;truth annotations used solely for data audit',selection='uniform temporal per TRAIN episode;no teacher error or development-label selection',
        initialization='identical frozen fresh5/6weights;independent fresh Adam,no historical optimizer restoration',architecture='unchanged',loss='unchanged .5steerMSE+.02driveMSE,staticdesired',optimizer='Adam',lr=.0003,batchsize=64,order_seed=1009001,
        max_updates_per_arm=800,max_shared_optimization_seconds=180,exposure_per_arm_if800=51200,future=future,julia=json.loads((previous/'contract.json').read_text())['julia'],
        isolation='TRAIN and already-used development RGB/source episode disjoint;old heldout unread;newTEST unchanged and not released unless normal6/6 and visualgate pass',
        confounds='learner states and desired actions replace teacher states;cannot attribute solely to any geometric feature,weather or rendering history;continuous frames correlated,only3new episodes/side',
        max_new_bytes=2147483648,min_free_bytes=16106127360,published=False,uploaded=False,inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',contract);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print(json.dumps(dict(frozen=True,arms=stats,common=384,max_paired_updates=800,shared_seconds=180)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['freeze','train']);p.add_argument('--output',required=True);p.add_argument('--previous');p.add_argument('--dagger');p.add_argument('--development');a=p.parse_args();root=pathlib.Path(a.output).resolve()
    if a.action=='freeze':freeze(root,*[pathlib.Path(getattr(a,k)).resolve() for k in ('previous','dagger','development')])
    else:train(root)
