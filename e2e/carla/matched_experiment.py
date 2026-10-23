#!/usr/bin/env python3
"""Freeze then run one matched-source offline experiment; no implicit CARLA start."""
import argparse,copy,csv,hashlib,json,os,pathlib,shutil,subprocess,time
try:import tomllib as tomli
except ImportError:import tomli
from verify_directed import verify
from matched_metrics import parts,read_predictions,benefit_gate
REPO=pathlib.Path(__file__).resolve().parents[2]
def digest(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def write_json(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')

def freeze(root,args):
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('output must be empty; no duplicate experiment')
    directed=pathlib.Path(args.directed).resolve();support=pathlib.Path(args.support).resolve()
    certificate=verify(directed/'run-v1',support/'run-v1');assert certificate['full_manifests_verified']
    # Use the existing final byte-identical FULL manifests, not another selection.
    matching=directed/'run-v1/matching';oldplan=json.loads((matching/'contract.json').read_text())
    selection=root/'selection';selection.mkdir()
    for source,name in [(matching/'state_weather/old128.csv','old128.csv'),(matching/'state_weather/new128.csv','new128.csv'),(pathlib.Path(oldplan['development']),'development.csv')]:shutil.copy2(source,selection/name)
    initial=pathlib.Path(args.initial).resolve();baseline=pathlib.Path(args.baseline).resolve()
    assert digest(baseline)=='d5818f9275c848b1b2be32d147965483daf1c93919e88b5a225f11355bc2b808'
    paths=dict(sources=oldplan['paths'],old_manifest=str(selection/'old128.csv'),new_manifest=str(selection/'new128.csv'),development=str(selection/'development.csv'),checkpoint=str(initial))
    paths.update({k+'_sha256':digest(paths[k]) for k in ('old_manifest','new_manifest','development','checkpoint')})
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    road=pathlib.Path(args.road).resolve();catalog=copy.deepcopy(json.loads((road/'run-v1/train-catalog.json').read_text()));catalog['cases']=[dict(copy.deepcopy(next(c for c in catalog['cases'] if c['road']==13 and c['road_kind']==side and c['id'].endswith('_center'))),id=side+'_matched_probe',initial_offset_m=.18 if side=='left' else -.18,initial_yaw_deg=-1. if side=='left' else 1.) for side in ('left','right')]
    write_json(root/'conditional-development-catalog.json',catalog)
    sources=[q for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)]+[REPO/'docs/CARLA_MATCHED_FIT.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),arms=['old_two','new_six'],arm_unique_images=128,shared_teacher_images=112,different_recovery_images=16,left_right=[64,64],recovery_per_side=8,new_episode_per_side=3,
        architecture='original36626-parameter raw RGB CNN,RGB/speed/navigation only',initial_seed=77001,initial_parameter_sha256='113895a1679610c9df4787c22b1e513143c5ce28f66f44172106403884cda294',checkpoint=str(initial),baseline=str(baseline),
        training=dict(loss='original mean squared[steer,.2*drive] errors',optimizer='original continuous Adam',learning_rate=.0003,batch_size=64,seed=77002,max_updates_per_arm=800,max_seconds_per_arm=180,max_epochs_per_arm=400,expected_exposure_per_arm=51200,recovery_exposure_fraction=.375,paired='same slot permutations,cyclic category deck and per-slot exposure; recovery pixel identities differ',stop_on_train_success=False,augmentation=False,preprocessing='unchanged raw RGB/255,speed/8,navigation onehot'),
        development='existing used96,24 per side/driver; episode/input/RGB isolated,not new test; never used for stopping',sign=dict(target_threshold=.02,raw_wrong='abs(target)>.02 and target*prediction<0',obvious_wrong='raw wrong and abs(prediction)>.05; strict greater; near-zero targets excluded'),
        offline_gate=dict(absolute='candidate TRAIN and DEV each side original loss<=1e-4,steerMAE<=.005/max<=.02,driveMAE<=.02/max<=.05,raw wrong0',primary='DEV right_learner_negative target<-.02 at least8,MAE<=.90control,max<=control',no_regression='DEV each side and side/driver MAE<=1.05control,max<=max(.02,1.05control); raw and obvious wrong counts<=control',budget='both exactly800updates/51200draws,batch64,same initialization,paired sampling and exposures; time stop invalidates benefit'),
        conditional_closed_loop=dict(enabled_only_if_offline_gate_passes=True,models=['old_two','new_six','original_road_model1'],catalog=str(root/'conditional-development-catalog.json'),seeds=[913001,913002],modes=['normal','black','frozen','shuffle','speed_only','fixed'],episodes=36,max_steps_per_episode=300,max_wall_seconds_per_model=1800,quality='Epic',map='Town01',camera_physics='unchanged formal',ports=[25200,25201],container='juliafun-carla-matched-20261022',no_teacher_assistance=True,criteria='strict inherited route/goal/pose/lane/collision/reversal; new normal2/2 and >=each ablation/control/original+1; report all failures; same initial3D/recipe cannot imply identical image',max_new_bytes=2147483648,min_free_bytes=16106127360,min_runtime_start_free_bytes=42949672960),
        source_limit='same road and recipe; old measured weather/full3D absent; matched observed fields not full scene equivalence',max_offline_stage_wall_seconds=600,heldout=0,collection=0,published=False,uploaded=False,julia=args.julia,
        inputs={str(p):digest(p) for p in [initial,baseline,directed/'final-manifest-certificate-verified.json',matching/'contract.json',root/'paths.toml',root/'conditional-development-catalog.json',*selection.glob('*.csv')]},sources={str(q.relative_to(REPO)):digest(q) for q in sources})
    write_json(root/'precheck.json',certificate);write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for q in sources:
        dst=root/'source'/q.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(q,dst)
    print('Frozen two arms128 each,800updates/180seconds each,37.5% recovery; no training yet',flush=True)

def summarize(root):
    summary=tomli.loads((root/'fits/summary.toml').read_text());results=summary['results'];assert len(results)==2
    scores={};sampling=[];exposure=[]
    for arm in ('old_two','new_six'):
        folder=root/'fits'/arm;scores[arm]={split:parts(read_predictions(folder/('final-'+split+'.csv'))) for split in ('train','development')}
        sampling.append((folder/'sampling.csv').read_bytes())
        with (folder/'exposure.csv').open() as stream:exposure.append([r['exposures'] for r in csv.DictReader(stream)])
    paired=sampling[0]==sampling[1] and exposure[0]==exposure[1];gate=benefit_gate(results,scores,paired)
    write_json(root/'scores.json',scores);write_json(root/'gate.json',gate)
    write_json(root/'outcome.json',dict(status='offline_complete',arms=2,updates=[r['updates'] for r in results],exposures=[r['images_exposed'] for r in results],paired_sampling=paired,offline_gate=gate,conditional_closed_loop_required=gate['passed'],closed_loop_episodes=0,collection=0,heldout=0,published=False,uploaded=False))
    print(json.dumps(gate),flush=True)

def run(root):
    if (root/'fits').exists():raise ValueError('fit output exists; never implicitly restart')
    plan=json.loads((root/'contract.json').read_text());assert digest(root/'contract.json')==(root/'contract.sha256').read_text().strip()
    for path,h in plan['inputs'].items():assert digest(path)==h,path
    for name,h in plan['sources'].items():assert digest(REPO/name)==h,name
    started=time.monotonic();peak=0
    argv=[plan['julia'],'--startup-file=no','--project=e2e','e2e/run_carla_matched.jl','--plan',str(root/'paths.toml'),'--output',str(root/'fits')]
    env=dict(os.environ,JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (root/'fit.log').open('w') as log:
        child=subprocess.Popen(argv,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                used=sum(p.stat().st_size for p in root.rglob('*') if p.is_file());free=shutil.disk_usage(root).free;peak=max(peak,used)
                if used>2147483648 or free<16106127360 or time.monotonic()-started>600:raise RuntimeError('fixed stage disk/free-space/wall budget reached')
                time.sleep(2)
            code=child.returncode
        finally:
            if child.poll() is None:child.terminate();child.wait(timeout=30)
    write_json(root/'execution.json',dict(exit=code,elapsed_seconds=time.monotonic()-started,peak_file_bytes=peak,remaining_free_bytes=shutil.disk_usage(root).free))
    if code:raise RuntimeError('fit failed; preserve outputs,no retry')
    summarize(root)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',choices=['freeze','run'],required=True);p.add_argument('--output',required=True)
    for name in ('directed','support','initial','baseline','road','julia'):p.add_argument('--'+name)
    a=p.parse_args();root=pathlib.Path(a.output).resolve()
    if a.action=='freeze':
        if not all(getattr(a,n) for n in ('directed','support','initial','baseline','road','julia')):p.error('freeze needs all existing source paths')
        freeze(root,a)
    else:run(root)
