"""Frozen GT-only support matching of existing TRAIN/DEV, using cached policy outputs."""
import argparse,collections,csv,json,math,pathlib,shutil,subprocess,time
import numpy as np
from identifiability_audit import Sources,teacher,sha,tensor,input_hash,write
from route_scenarios import project,angle
try:import tomllib as tomli
except ImportError:import tomli
REPO=pathlib.Path(__file__).resolve().parents[2]
VARIABLES=('speed','cte','heading','progress','desired_steer','curvature')


def curvature(case,frame,previous_s):
    p=frame['vehicle_pose'];yaw=math.radians(p['rotation_deg'][1]);x,y=p['location'][:2];_,s,_=project(case['points'],x-1.4*math.cos(yaw),y-1.4*math.sin(yaw),previous_s);speed=math.hypot(*frame['vehicle_velocity'][:2]);points=case['points'];at=min(range(len(points)),key=lambda i:abs(points[i]['s']-min(s+max(3.5,1.2*speed),points[-1]['s'])));a,b=points[max(0,at-2)],points[min(len(points)-1,at+2)]
    return angle(math.radians(b['yaw']-a['yaw']))/max(b['s']-a['s'],.1)


def deltas(query,reference):
    return {k:abs(angle(query[k]-reference[k]) if k=='heading' else query[k]-reference[k]) for k in VARIABLES}


def select_reference(query,references,limits):
    candidates=[]
    for r in references:
        if r['side']!=query['side']:continue
        d=deltas(query,r);distance=sum((d[k]/limits[k])**2 for k in VARIABLES);violations=[k for k in VARIABLES if d[k]>limits[k]];candidates.append(dict(reference_id=r['id'],reference_frame=r['frame'],distance=distance,deltas=d,violations=violations))
    if not candidates:return dict(matched=False,chosen=None,closest=None,candidates=[])
    candidates.sort(key=lambda r:(r['distance'],r['reference_frame'],r['reference_id']));valid=[c for c in candidates if not c['violations']]
    return dict(matched=bool(valid),chosen=valid[0] if valid else None,closest=candidates[0],candidates=candidates)


def freeze(base,root):
    if root.exists():raise ValueError('new audit output required')
    base=pathlib.Path(base).resolve();root=pathlib.Path(root);proposal=base/'carla-weather-pair-evidence/NEXT_OFFLINE_PROTOCOL.json';p=json.loads(proposal.read_text());assert p['status']=='PROPOSAL_NOT_EXECUTED' and p['minimum_matches_per_DEV_episode']==5 and p['max_pair_comparisons']==800
    limits=dict(zip(VARIABLES,[p['matching'][k] for k in ('speed_max','cte_max','heading_rad_max','progress_max','desired_steer_max','local_pursuit_curvature_max')]));plan=dict(version='state_support_v1',proposal_sha256=sha(proposal),limits=limits,minimum_unique_query_source_frames_per_episode=5,max_pairs=800,max_seconds=60,max_output_bytes=67108864,min_free_bytes=16106127360,metric='sum squared pervariable residual/tolerance;ALL6hardgates inclusive;headingwrapped;ties earliestreferenceframe thenid',reference_reuse='allowed and reported;oneTRAINepisode/direction,not independent matches',selection='state/targetGT only;never pixels/features/prediction/error',primary='all4DEVepisodes>=5matchedquerysourceframes;then bothleft mean DEV absoluteerror-minuspairedTRAINabsoluteerror>=.03 supports conditionalresidualgap;else notsupported;insufficientsupport=inconclusive',GT_diagnostics=['lane direction','signedcte','signedheading','routeprogress','localpursuittargetcurvature','teacherstaticdesiredsteer'],ordinary_ego_sensor='horizontal speed',policy_inputs='unchanged saved RGB,speed,command2;no GT passed to model',model='frozenfresh4a2fbf6a91af4ae9d772823c9840a92486d99209c0f0223ae9c70cb69d532614',training=0,neural_forwards=0,simulation=0,heldout=0,pushed=False,uploaded=False)
    root.mkdir(parents=True);write(root/'protocol.json',plan);(root/'protocol.sha256').write_text(sha(root/'protocol.json')+'\n');src=Sources();src.track(proposal);old=base/'carla-identifiability-evidence';new=base/'carla-weather-pair-evidence/run-v2';oldrows=list(csv.DictReader(src.track(old/'records.csv').open()));ledger=list(csv.DictReader(src.track(new/'collection/ledger.csv').open()));native=json.loads(src.track(new/'native-analysis.json').read_text());assert native['accepted'] and native['weather_readback_max_delta']==0
    contracts={k:json.loads(src.track(p/'contract.json').read_text()) for k,p in [('old',old),('new',new)]};checkpoint=base/'carla-multiroad-evidence/study-v3/learning/fits/fresh/diagnostic-policy.jls';expected=plan['model'][11:];assert sha(src.track(checkpoint))==expected and contracts['old']['inputs'][str(checkpoint)]==expected and contracts['new']['models_sha256']['fresh']==expected
    oldproof=tomli.loads(src.track(old/'inference/proof.toml').read_text());newproof=tomli.loads(src.track(new/'replay/proof.toml').read_text());assert oldproof['records']==len(oldrows) and newproof['samples']==len(ledger) and all(m['unchanged'] for m in oldproof['models']) and newproof['parameters_unchanged'] and newproof['all_actual_context_hashes_match'];shadows=list(csv.DictReader(src.track(new/'collection/shadows.csv').open()));records=[];metadata=[]
    def add(role,stage,ep,frame_id,case,catalog,cache_index,cached_row,step):
        info,ready,frames,previous=src.episode(stage,ep);f=frames[frame_id];folder=stage/f'collection/telemetry/episode{ep}';image=src.track(folder/f['rgb_file']);pixels=tensor(image);speed=float(cached_row['speed']);ih=input_hash(pixels,speed,2);raw=teacher(case,catalog,info,f,previous[frame_id]);desired=max(-.7,min(.7,raw[0]));label=float(cached_row['desired_steer']);assert abs(desired-label)<1e-9 and abs(speed-f['ground_speed'])<1e-5 and hashlib_sha(pixels.tobytes(order='F'))==cached_row.get('image_sha256',cached_row.get('source_sha256'))
        assert ih==cached_row['input_sha256']
        values=dict(speed=f['ground_speed'],cte=f['route']['signed_cte'],heading=f['route']['signed_heading'],progress=f['route']['s'],desired_steer=desired,curvature=curvature(case,f,previous[frame_id]));assert all(math.isfinite(v) for v in values.values())
        physics=dict(info['vehicle_physics']);physics['wheels']=[{k:v for k,v in w.items() if k!='position'} for w in physics['wheels']];metadata.append(dict(camera=info['actor_camera_attributes'],physics=physics,mount=f['nominal_mount'],world_settings=info['world_settings'],weather=f['weather']));records.append(dict(id=len(records)+1,role=role,side=case['side'],episode=ep,source_stage=str(stage),frame=frame_id,step=step,cache_index=cache_index,file=str(image),input_sha256=ih,image_sha256=hashlib_sha(pixels.tobytes(order='F')),**values))
    for i,r in enumerate(oldrows):
        if r['group']!='teacher_new' or r['kind'] not in ('left','right'):continue
        stage=pathlib.Path(r['stage']);catalog=json.loads(src.track(stage/'catalog.json').read_text());case=next(c for c in catalog['cases'] if c['id']==r['case']);add('reference',stage,int(r['episode']),int(r['frame']),case,catalog,i,r,int(r['step']))
    catalog=json.loads(src.track(new/'catalog.json').read_text());allowed={e['episode'] for e in native['episodes'] if e['profile']=='Town01_saved_full'}
    for i,r in enumerate(ledger):
        if int(r['episode']) not in allowed or int(r['step'])>10:continue
        shadow=shadows[3*i+2];assert shadow['model']=='fresh' and shadow['source_frame']==r['source_frame'];case=next(c for c in catalog['cases'] if c['id']==r['case']);add('query',new,int(r['episode']),int(r['source_frame']),case,catalog,i,dict(r,input_sha256=shadow['policy_input_sha256']),int(r['step']))
    assert collections.Counter(r['role'] for r in records)==dict(reference=20,query=40);reference_weather=metadata[0]['weather'];assert len(reference_weather)==14;weather_delta=max(abs(m['weather'][k]-reference_weather[k]) for m in metadata for k in reference_weather);assert weather_delta<=1e-4
    assert all(all(m[k]==metadata[0][k] for k in ('camera','physics','mount','world_settings')) for m in metadata)
    write(root/'records.json',records);write(root/'metadata-certificate.json',dict(records=60,actual_weather_fields=14,max_weather_difference=weather_delta,camera_physics_mount_settings_equal=True,reference_episodes=2,query_episodes=4,teacher_labels_verified=True,model_checkpoint_sha256=expected,model_inputs_unchanged=True));src.track(root/'records.json');src.track(root/'metadata-certificate.json');src.track(root/'protocol.json')
    for folder in (old/'inference',new/'replay'):
        for feature in ('predictions','conv3','dense48'):src.track(folder/('fresh-'+feature+'.f32'))
    sources=list((REPO/'e2e/carla').glob('*.py'))+[REPO/'docs/CARLA_STATE_SUPPORT.md'];write(root/'paths.json',dict(reference_cache=str(old/'inference'),query_cache=str(new/'replay'),reference_size=len(oldrows),query_size=len(ledger)));src.track(root/'paths.json');write(root/'contract.json',dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),inputs={str(f):sha(f) for f in sorted(src.files)},sources={str(f.relative_to(REPO)):sha(f) for f in sources},training=0,neural_forwards=0,simulation=0,heldout=0));(root/'contract.sha256').write_text(sha(root/'contract.json')+'\n')
    for f in sources:dst=root/'source'/f.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst)
    print(json.dumps(dict(frozen=True,reference=20,queries=40,weather_max_delta=weather_delta,maximum_pairs=800,neural_forwards=0)))


def hashlib_sha(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def run(root):
    root=pathlib.Path(root);out=root/'analysis.json'
    if out.exists():raise ValueError('new analysis output required')
    contract=json.loads((root/'contract.json').read_text());assert sha(root/'contract.json')==(root/'contract.sha256').read_text().strip()
    for p,h in contract['inputs'].items():assert sha(p)==h,p
    for p,h in contract['sources'].items():assert sha(REPO/p)==h,p
    start=time.monotonic();plan=json.loads((root/'protocol.json').read_text());rows=json.loads((root/'records.json').read_text());paths=json.loads((root/'paths.json').read_text());references=[r for r in rows if r['role']=='reference'];queries=[r for r in rows if r['role']=='query'];assert len(references)*len(queries)<=plan['max_pairs'];cached={};pixels={}
    for role in ('reference','query'):
        n=paths[role+'_size'];folder=pathlib.Path(paths[role+'_cache']);cached[role]={k:np.fromfile(folder/('fresh-'+k+'.f32'),np.float32).reshape(d,n,order='F').T for k,d in [('predictions',2),('conv3',640),('dense48',48)]}
    for r in rows:pixels[r['id']]=tensor(pathlib.Path(r['file'])).ravel(order='F')
    matches=[];matrix=[]
    for q in queries:
        selected=select_reference(q,references,plan['limits']);item=dict(query_id=q['id'],episode=q['episode'],side=q['side'],source_frame=q['frame'],matched=selected['matched'],chosen=selected['chosen'],closest=selected['closest'],same_direction_candidates=len(selected['candidates']),individual_gate_counts={k:sum(c['deltas'][k]<=plan['limits'][k] for c in selected['candidates']) for k in VARIABLES})
        for c in selected['candidates']:matrix.append(dict(query_id=q['id'],**c))
        if item['matched']:
            ref=next(r for r in references if r['id']==item['chosen']['reference_id']);qi,ri=q['cache_index'],ref['cache_index'];qp=float(cached['query']['predictions'][qi,0]);rp=float(cached['reference']['predictions'][ri,0]);item.update(query_prediction=qp,reference_prediction=rp,query_target=q['desired_steer'],reference_target=ref['desired_steer'],query_abs_error=abs(qp-q['desired_steer']),reference_abs_error=abs(rp-ref['desired_steer']),RGB_RMS=float(np.sqrt(np.mean((pixels[q['id']]-pixels[ref['id']])**2))),conv3_RMS=float(np.sqrt(np.mean((cached['query']['conv3'][qi]-cached['reference']['conv3'][ri])**2))),dense48_RMS=float(np.sqrt(np.mean((cached['query']['dense48'][qi]-cached['reference']['dense48'][ri])**2))))
        matches.append(item)
    summaries=[]
    for ep in sorted({q['episode'] for q in queries}):
        selected=[q for q in queries if q['episode']==ep];cases=[m for m in matches if m['episode']==ep];valid=[m for m in cases if m['matched']];refs=collections.Counter(m['chosen']['reference_id'] for m in valid);summary=dict(episode=ep,side=selected[0]['side'],queries=len(selected),unique_query_source_frames=len({m['source_frame'] for m in valid}),matched=len(valid),support_passed=len({m['source_frame'] for m in valid})>=5,distinct_reference_frames=len(refs),reference_reuse_counts=dict(refs),individual_gate_query_support={k:sum(m['individual_gate_counts'][k]>0 for m in cases) for k in VARIABLES},unmatched_closest_failures=dict(collections.Counter(k for m in cases if not m['matched'] for k in m['closest']['violations'])))
        if valid:summary.update(query_MAE=float(np.mean([m['query_abs_error'] for m in valid])),matched_reference_MAE=float(np.mean([m['reference_abs_error'] for m in valid])),paired_error_gap=float(np.mean([m['query_abs_error']-m['reference_abs_error'] for m in valid])),max_residual={k:max(m['chosen']['deltas'][k] for m in valid) for k in VARIABLES},RGB_RMS_mean=float(np.mean([m['RGB_RMS'] for m in valid])),conv3_RMS_mean=float(np.mean([m['conv3_RMS'] for m in valid])),dense48_RMS_mean=float(np.mean([m['dense48_RMS'] for m in valid])))
        summaries.append(summary)
    gate=all(s['support_passed'] for s in summaries);primary='insufficient_support_inconclusive' if not gate else 'supports_conditional_residual_left_transfer_gap' if all(s['paired_error_gap']>=.03 for s in summaries if s['side']=='left') else 'predeclared_left_gap_not_supported';seconds=time.monotonic()-start;assert seconds<=plan['max_seconds'] and shutil.disk_usage(root).free>plan['min_free_bytes'];result=dict(primary=primary,support_gate_passed=gate,summaries=summaries,matches=matches,pair_comparisons=len(queries)*len(references),same_direction_comparisons=len(matrix),all_candidate_diagnostics=matrix,selection_uses_policy_errors=False,training=0,neural_forwards=0,simulation=0,heldout=0,seconds=seconds,limits=plan.get('result_limits','GTmatching is analysis only;approximate intrinsiclane states/targets,not exactglobalstate or inputidentity;oneTRAINepisode/direction,reusedcorrelatedframes;no unique appearancecausality or newdrivingscore'));write(out,result);assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<=plan['max_output_bytes'];print(json.dumps(dict(primary=primary,summaries=summaries,seconds=seconds)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',choices=['freeze','run'],required=True);p.add_argument('--base',default='..');p.add_argument('--output',required=True);a=p.parse_args();freeze(pathlib.Path(a.base).resolve(),pathlib.Path(a.output).resolve()) if a.action=='freeze' else run(pathlib.Path(a.output).resolve())
