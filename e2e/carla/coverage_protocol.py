"""Freeze metadata union of existing manifests; no selection, inference or fit."""
import argparse,csv,hashlib,json,pathlib,shutil,subprocess
try:import tomllib as tomli
except ImportError:import tomli
from train_support import native_rows,CALIPERS,WEATHER
REPO=pathlib.Path(__file__).resolve().parents[2]
def digest(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def read(path):
    with pathlib.Path(path).open() as stream:return list(csv.DictReader(stream))
def freeze(matched,directed,root):
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('output must be empty')
    matched=pathlib.Path(matched).resolve();directed=pathlib.Path(directed).resolve();data_plan=matched/'paths.toml';paths=tomli.loads(data_plan.read_text())
    rows,_,_=native_rows(paths['sources']);byindex={int(r['index']):r for r in rows};sets={key:read(paths[key]) for key in ('old_manifest','new_manifest','development')}
    assert [len(v) for v in sets.values()]==[128,128,96]
    for key,items in sets.items():
        assert digest(paths[key])==paths[key+'_sha256']
        for r in items:
            actual=byindex[int(r['index'])];assert actual['tensor_sha256']==r['tensor_sha256'] and actual['role']==('development' if key=='development' else 'train')
    chosen=sorted({int(r['index']) for items in sets.values() for r in items});assert len(chosen)==240
    union=[dict(byindex[i],measured_cloudiness='',measured_sun_altitude='',measured_sun_azimuth='',weather_basis='seed_expected_only') for i in chosen]
    inputs=[data_plan,*[pathlib.Path(paths[k]) for k in sets],matched/'contract.json'];telemetry={}
    for r in union:
        if r['collection_dataset']=='directed_learner':
            ep=r['episode'].split(':')[-1];path=directed/'collection/telemetry'/('episode'+ep)/'frames.jsonl'
            if ep not in telemetry:telemetry[ep]={x['frame']:x for x in map(json.loads,path.read_text().splitlines())};inputs.append(path)
            actual=telemetry[ep][r['source_frame']]['weather'];r.update(measured_cloudiness=actual['cloudiness'],measured_sun_altitude=actual['sun_altitude_angle'],measured_sun_azimuth=actual['sun_azimuth_angle'],weather_basis='seed_expected_and_new_measured')
    unionpath=root/'union240.csv'
    with unionpath.open('w') as stream:w=csv.DictWriter(stream,fieldnames=list(union[0]));w.writeheader();w.writerows(union)
    plan=dict(data_plan=str(data_plan),union_manifest=str(unionpath))
    for arm in ('old_two','new_six'):
        p=matched/'fits'/arm/'diagnostic-policy.jls';plan[arm+'_checkpoint']=str(p);inputs.append(p)
        inputs.extend(matched/'fits'/arm/name for name in ('final-train.csv','final-development.csv','exposure.csv'))
    inputs.extend([unionpath,*[pathlib.Path(r['file']) for r in union]])
    plan.update(input_paths=list(map(str,inputs)),input_sha256=[digest(p) for p in inputs]);(root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in plan.items())+'\n')
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_VISUAL_COVERAGE.md']
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),union_count=240,manifests='original128/arm+existingDEV96; 112 shared teacher; no new selection',checkpoints='existing frozen final old_two/new_six',preprocessing='uint8RGB H40 W64 -> Float32 W64 H40 C3 /255;speed m/s /8;all navigation2',
        spaces=dict(pixel_rms='all7680raw channels RMS,no normalization',region_rms='6fixed 2rowsx3cols:per region RGB mean/std plus grayscale horizontal/vertical absolute edge means=48;RMS',conv1='cosine flattened postReLU',conv2='cosine flattened postReLU',conv3='cosine flattened postReLU',dense48='cosine encoder output',head32='cosine head ReLU RGB+speed/nav',actions='RMS of2 tanh outputs;not an input metric'),regions=dict(y_edges=[0,20,40],x_edges=[0,21,43,64],gray=[.299,.587,.114]),distance='one fixed metric per space;no whitening/PCA/learned threshold;cos zerozero0,zero/nonzero1',
        nearest='DEV96 to fullTRAIN128,to same side64,and same side/driver/targetsign stratum(empty reported);TRAIN128 LOO excludingidentity plus crossepisode LOO;ties lowestglobalindex',distance_matrices=14,matrix_samples=240,nearest_queries=8704,
        reporting='TRAIN LOO and DEV distances quantiles; descriptive p95 TRAIN LOO exceedance;all groups,correct/wrong counts;no independent OOD test or causal claim',state_profiles={'state':{k:CALIPERS[k] for k in ('speed','cte','heading','progress')},'state_target':{k:CALIPERS[k] for k in ('speed','cte','heading','progress','desired_steer')},'state_target_weather':dict({k:CALIPERS[k] for k in ('speed','cte','heading','progress','desired_steer')},**WEATHER)},
        state_distance='maximum absolute delta/originalcaliper;sun azimuth circular;nearest state and simultaneous<=1 count,never modify matching',weather='oldTRAIN/DEV actual weather missing;report expected seed recipe;new16 measured available;not scene equivalence',target_sign_threshold=.02,obvious_prediction_margin=.05,
        contact_sheet='all7oldTRAINrightnegative+7newTRAINrightnegative+18DEVrightnegative=32 raw images,no cherry picking,local only',max_model_forwards=4,sample_model_passes=960,max_stage_seconds=240,max_new_bytes=2147483648,min_free_bytes=16106127360,gradients=0,optimizer_steps=0,counterfactuals=0,collection=0,carla=0,heldout=0,published=False,uploaded=False,
        inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    (root/'contract.json').write_text(json.dumps(contract,indent=2,sort_keys=True)+'\n');(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print('Frozen240 input union,4 model forwards,8 spaces/model,8704 nearest queries; no optimization',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--matched',required=True);p.add_argument('--directed',required=True);p.add_argument('--output',required=True);a=p.parse_args();freeze(a.matched,a.directed,pathlib.Path(a.output).resolve())
