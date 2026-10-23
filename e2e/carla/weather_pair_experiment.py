"""Freeze and execute the previously registered eight-reset weather DEV diagnosis."""
import argparse,copy,json,pathlib,shutil,signal,subprocess
from state_probe_experiment import REPO,digest,write_json,run
from runtime import IMAGE
from weather_pair_sidecar import weather_case_id


def freeze(base,root):
    if root.exists():raise ValueError('new study directory required')
    proposal=base/'carla-identifiability-evidence/NEXT_WEATHER_PROTOCOL.json';p=json.loads(proposal.read_text());assert p['status']=='PROPOSAL_NOT_EXECUTED' and p['max_resets']==8 and len(p['episodes'])==8 and p['training']==0
    source=base/'carla-multiroad-evidence/study-v2/teacher-development/catalog.json';catalog=json.loads(source.read_text());catalog['purpose']='weather_pair_DEV';cases=[]
    for side in ('left','right'):
        original=next(c for c in catalog['cases'] if c['side']==side)
        for profile,weather in p['weather_profiles'].items():
            case=copy.deepcopy(original);case.update(id=weather_case_id(side,profile),weather_contract=weather,target_offset_m=0.,target_yaw_deg=0.,probe_spawn_s=2.5);cases.append(case)
    catalog['cases']=cases;root.mkdir(parents=True);write_json(root/'catalog.json',catalog);executed=copy.deepcopy(p);executed.update(status='FROZEN_EXECUTION_V1',actual_weather_tolerance=1e-4,model_driving=False,teacher_partial_window_only=True);write_json(root/'protocol.json',executed)
    models=dict(original12=base/'carla-ready-evidence/center-learning-v2/fits/fresh/diagnostic-policy.jls',control=base/'carla-multiroad-evidence/study-v3/learning/fits/control/diagnostic-policy.jls',fresh=base/'carla-multiroad-evidence/study-v3/learning/fits/fresh/diagnostic-policy.jls');expected=['00727d52ee032069dbddca0a395981e766776b732387dc08cfc8059fa87a2113','d739c9c6493e0cd64534a0c5894237fbbc318da17d3a4982a3767dd506728afd','4a2fbf6a91af4ae9d772823c9840a92486d99209c0f0223ae9c70cb69d532614'];assert list(map(digest,models.values()))==expected
    inputs=[proposal,source,root/'catalog.json',root/'protocol.json',*models.values()];paths=dict(catalog=str(root/'catalog.json'),case_ids=[weather_case_id(e['side'],e['profile']) for e in p['episodes']],seeds=[e['seed'] for e in p['episodes']],model_names=list(models),model_paths=list(map(str,models.values())),input_paths=list(map(str,inputs)),input_sha256=list(map(digest,inputs)));(root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    prior=sum(f.stat().st_size for rel in ('carla-ready-evidence','carla-unseen-evidence','carla-multiroad-evidence','carla-identifiability-evidence') for f in (base/rel).rglob('*') if f.is_file());sources=[f for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for f in folder.glob(pattern)]+[REPO/'docs/CARLA_WEATHER_PAIRS.md']
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),episodes=p['episodes'],max_resets=8,max_main_steps=20,primary_first_steps=10,max_preparation_ticks=32,max_source_observations=160,max_camera_captures=640,max_online_model_forwards=480,models_sha256=dict(zip(models,expected)),map='Town02',client=str(base/'carla-client'),julia='/home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia',container='juliafun-carla-weather-pairs-20261022',image=IMAGE,ports=[25200,25201],quality='Epic',max_native_wall_seconds=600,max_offline_stage_seconds=600,max_new_bytes=2147483648,max_stage_new_bytes=268435456,min_free_bytes=16106127360,prior_accounted_bytes=prior,training=0,heldout=0,model_driving=False,published=False,uploaded=False,inputs={str(f):digest(f) for f in inputs+[root/'paths.toml']},sources={str(f.relative_to(REPO)):digest(f) for f in sources})
    write_json(root/'contract.json',contract);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for f in sources:
        dst=root/'source'/f.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst)
    print(json.dumps(dict(frozen=True,resets=8,max_teacher_main_steps=160,max_model_shadows=480,training=0,model_driving=False,global_prior_bytes=prior)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',choices=['freeze','run'],required=True);p.add_argument('--base',default='..');p.add_argument('--output',required=True);a=p.parse_args();root=pathlib.Path(a.output).resolve();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if a.action=='freeze':freeze(pathlib.Path(a.base).resolve(),root)
    else:run(root,budget_root=root.parent,program='e2e/run_carla_weather_pairs.jl',audit_script='e2e/carla/analyze_weather_pairs.py')
