"""Freeze unique TRAIN manifests without using development targets to choose data."""
import csv,json,pathlib,collections
import numpy as np
try:import tomllib as tomli
except ImportError:import tomli
from center_learning_experiment import uniform_episode_sample
from multiroad_experiment import protocol,quality,snapshot
from state_probe_experiment import digest,write_json


def unique_even(rows,count,excluded):
    seen=set(excluded);pool=[]
    for r in sorted(rows,key=lambda r:int(r['source_frame'])):
        h=r['tensor_sha256']
        if h not in seen:pool.append(r);seen.add(h)
    if len(pool)<count:raise ValueError('insufficient unique TRAIN route/driver images;no repeated frames or extra collection')
    ids=[round(i*(len(pool)-1)/(count-1)) for i in range(count)] if count>1 else [len(pool)//2]
    if len(set(ids))!=count:raise ValueError('unique sampling failed')
    return [pool[i] for i in ids]


def unique_episode_even(rows,count,excluded):
    groups=collections.defaultdict(list)
    for r in rows:groups[r['episode']].append(r)
    if not groups or count<len(groups):raise ValueError('insufficient episode quota')
    selected=[];seen=set(excluded)
    for j,episode in enumerate(sorted(groups)):
        quota=count//len(groups)+int(j<count%len(groups))
        chosen=unique_even(groups[episode],quota,seen)
        selected+=chosen;seen.update(r['tensor_sha256'] for r in chosen)
    return selected


def native_rows(stage,catalog,offset,driver,prefix):
    data=stage/'collection';m=tomli.loads((data/'dataset.toml').read_text());assert m['split']=='train';cases={c['id']:c for c in json.loads(catalog.read_text())['cases']};frames=list(csv.DictReader((data/'frames.csv').open()));controls=list(csv.DictReader((data/'control.csv').open()));cache={};rows=[]
    for i,(f,c) in enumerate(zip(frames,controls),1):
        ep=int(f['episode']);case=cases[m['scenario_ids'][ep-1]]
        if ep not in cache:cache[ep]={r['frame']:r for r in map(json.loads,(data/'telemetry'/f'episode{ep}'/'frames.jsonl').read_text().splitlines())}
        s=cache[ep][int(f['source_frame'])]['route'];assert c['driver']==driver
        rows.append(dict(index=str(offset+i),side=case['side'],driver=driver,episode=prefix+':'+str(ep),case=case.get('training_route_id',case['id']),source_case=case['id'],role='train',file=str(data/f['file']),tensor_sha256=c['source_sha256'],speed=f['speed'],desired_steer=c['desired_steer'],desired_drive=str(float(c['desired_throttle'])-float(c['desired_brake'])),progress=str(s['s']),cte=str(s['signed_cte']),heading=str(s['signed_heading']),command='2',source_frame=f['source_frame'],target_frame=f['target_frame'],source_dataset=str(data),map=m['map'],road=str(case['road']),road_kind=case['road_kind']))
    return rows


def freeze(root):
    p=protocol(root);teacher=quality(root,'train');development=quality(root,'development');supplement=p.get('supplement_right',False);learner=root/('learner-supplement' if supplement else 'learner-train');assert json.loads((learner/'native-analysis.json').read_text())['accepted'];proof=tomli.loads((learner/'replay/proof.toml').read_text());assert proof['parameters_unchanged'] and proof['all_actual_input_hashes_match']
    study=root/'learning'
    if study.exists():raise ValueError('manifest study already exists')
    base=pathlib.Path(p['base']);oldmanifest=base/'carla-ready-evidence/center-learning-v1/fresh.csv';old=[dict(r,map='Town01',road='13',road_kind=r['side'],source_case=r['case']) for r in csv.DictReader(oldmanifest.open())];old_data=pathlib.Path(old[0]['source_dataset']);old_n=tomli.loads((old_data/'dataset.toml').read_text())['samples'];teacher_n=tomli.loads((teacher/'collection/dataset.toml').read_text())['samples']
    new_teacher=native_rows(teacher,root/'train-catalog.json',old_n,'teacher','multi_teacher');learner_stages=[learner]
    if supplement:
        original=pathlib.Path(p['reused_learner_stage']);outcome=json.loads((original/'outcome.json').read_text());analysis=json.loads((original/'native-analysis.json').read_text());replay=tomli.loads((original/'replay/proof.toml').read_text())
        assert outcome['status']=='bounded_complete' and all(s['exit']==0 for s in outcome['stages']) and not analysis['accepted'] and analysis['unique_images']['right']==10 and all(r['ready'] and r['collisions']==0 for r in analysis['results']) and replay['parameters_unchanged'] and replay['all_actual_input_hashes_match']
        original_n=tomli.loads((original/'collection/dataset.toml').read_text())['samples'];new_learner=native_rows(original,original/'catalog.json',old_n+teacher_n,'learner','multi_learner')+native_rows(learner,learner/'catalog.json',old_n+teacher_n+original_n,'learner','multi_supplement');learner_stages=[original,learner]
    else:new_learner=native_rows(learner,learner/'catalog.json',old_n+teacher_n,'learner','multi_learner')
    shared=uniform_episode_sample(old,128);sharedhash={r['tensor_sha256'] for r in shared};oldhash={r['tensor_sha256'] for r in old};control=shared+[r for r in old if r['tensor_sha256'] not in sharedhash];candidate=list(shared);excluded=set(oldhash)
    catalog=json.loads((root/'train-catalog.json').read_text())
    for case in catalog['cases']:
        t=unique_even([r for r in new_teacher if r['case']==case['id']],48,excluded);excluded.update(r['tensor_sha256'] for r in t)
        sample=unique_episode_even if supplement and case['side']=='right' else unique_even
        l=sample([r for r in new_learner if r['case']==case['id']],16,excluded);excluded.update(r['tensor_sha256'] for r in l);candidate+=t+l
    pools=dict(control=control,fresh=candidate);devhashes={r['source_sha256'] for r in csv.DictReader((development/'collection/control.csv').open())};stats={};inputs=[root/'protocol.json',pathlib.Path(p['physical_gate']),oldmanifest,teacher/'analysis.json',teacher/'native-extra-certificate.json',development/'analysis.json',development/'native-extra-certificate.json',development/'collection/control.csv',learner/'native-analysis.json',learner/'replay/proof.toml']
    for name,rows in pools.items():
        assert len(rows)==512 and len({r['tensor_sha256'] for r in rows})==512 and not {r['tensor_sha256'] for r in rows}&devhashes
        for r in rows:
            if r['map']!='Town01' or int(r['road']) not in (13,20,22) or r['role']!='train':raise ValueError('forbidden evaluation road/source in TRAIN')
            image=pathlib.Path(r['file']);raw=image.read_bytes();tensor=(np.frombuffer(raw,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F')
            import hashlib
            if hashlib.sha256(tensor).hexdigest()!=r['tensor_sha256']:raise ValueError('TRAIN pixel/tensor changed')
            inputs.append(image)
        stats[name]=dict(unique_images=512,episodes=len({r['episode'] for r in rows}),kind_counts=dict(collections.Counter(r['road_kind'] for r in rows)),driver_counts=dict(collections.Counter(r['driver'] for r in rows)),route_counts=dict(collections.Counter(r['case'] for r in rows)),learner_episode_counts=dict(collections.Counter(r['episode'] for r in rows if r['driver']=='learner')))
    assert sum(a['tensor_sha256']==b['tensor_sha256'] for a,b in zip(control,candidate))==256 and len({r['tensor_sha256'] for r in control}&{r['tensor_sha256'] for r in candidate})==256
    study.mkdir();columns=list(control[0])
    for name,rows in pools.items():
        file=study/(name+'.csv')
        with file.open('w') as stream:w=csv.DictWriter(stream,fieldnames=columns);w.writeheader();w.writerows(rows)
        inputs.append(file)
    checkpoint=pathlib.Path(p['checkpoint']);assert digest(checkpoint)==p['checkpoint_sha256'];inputs.append(checkpoint)
    datasets=[old_data,teacher/'collection']+[s/'collection' for s in learner_stages]
    for s in learner_stages:inputs +=[s/'outcome.json',s/'native-analysis.json',s/'replay/proof.toml',s/'catalog.json']
    for dataset in datasets:
        inputs +=[dataset/n for n in ('dataset.toml','frames.csv','control.csv')]
    inputs=list(dict.fromkeys(inputs));paths=dict(old_data=str(old_data),fresh_data=list(map(str,datasets)),checkpoint=str(checkpoint),control_manifest=str(study/'control.csv'),fresh_manifest=str(study/'fresh.csv'),order_seed=1209001,input_paths=list(map(str,inputs)),input_sha256=[digest(x) for x in inputs]);(study/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    plan=dict(julia=p['julia'],arms=stats,common_unique_images=256,changed_slots=256,optimization=p['optimization'],sampling='uniform temporal unique per route/driver,no target/error/DEV-label selection;entire old512teacher pool control',development_isolation='map-qualified road/episode disjoint and zero RGBhash intersection with independentDEV teacher observations;DEV not optimized',future_test='unchanged masterprotocol;no test pixels read',confounds='complete multiroad composition changes geometry/state/target/appearance distributions;not a single appearance-cause test',max_new_bytes=2147483648,min_free_bytes=16106127360,prior_accounted_bytes=p['prior_accounted_bytes'],pushed=False,uploaded=False)
    snapshot(study,plan,inputs+[study/'paths.toml']);print(json.dumps(dict(frozen=True,arms=stats,common=256,updates_each_max=800,shared_seconds_max=180)),flush=True)
