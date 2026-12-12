"""Freeze/run the registered eight-reset longitudinal-only DEV intervention."""
import argparse,copy,json,pathlib,shutil,signal,subprocess
from experiment_environment import julia_environment_files
from state_probe_experiment import REPO,digest,write_json,run
from runtime import IMAGE
from weather_contract import validate_weather_contract


def freeze(base,root):
    if root.exists():raise ValueError('new study directory required; no repeated resets')
    proposal=base/'carla-actual-train-support-evidence/NEXT_SPEED_CONTROL_PROTOCOL.json'
    p=json.loads(proposal.read_text())
    assert p['status']=='PROPOSAL_NOT_EXECUTED' and p['max_resets']==8 and len(p['episodes'])==8
    assert p['training']==0 and p['model_weights_changed'] is False
    checkpoint=base/'carla-multiroad-evidence/study-v3/learning/fits/fresh/diagnostic-policy.jls'
    assert digest(checkpoint)==p['model_sha256']
    source=base/'carla-multiroad-evidence/study-v2/teacher-development/catalog.json'
    catalog=json.loads(source.read_text());cases=[]
    for side in ('left','right'):
        case=copy.deepcopy(next(c for c in catalog['cases'] if c['side']==side))
        assert case['road']==17 and case['readiness_profile']=='center'
        case.update(id='speed_'+side,probe_spawn_s=2.5,target_offset_m=0.,target_yaw_deg=0.)
        cases.append(case)
    catalog.update(cases=cases,purpose='speed_control_DEV',study_max_resets=8,
                   weather_contract=validate_weather_contract(p['weather_contract']))
    episodes=[]
    for ep in p['episodes']:
        episodes.append(dict(case='speed_'+ep['side'],side=ep['side'],condition='repeat_'+str(ep['repeat']),
            seed=ep['seed'],mode='normal' if ep['mode']=='original_learned_drive' else 'governor',repeat=ep['repeat']))
    root.mkdir(parents=True);write_json(root/'catalog.json',catalog)
    protocol=copy.deepcopy(p);protocol.update(status='FROZEN_EXECUTION_V1',episodes=episodes,
        initial_pair_tolerances=dict(speed=.15,s=.25,signed_cte=.06,signed_heading_deg=1.5,z=.02,pitch=.5,roll=.5),
        full_pose='record full XYZ/rotation/camera poses; compare horizontal location<=.25m and wrapped yaw<=1.5deg in addition to original state tolerances',
        weather_readback_tolerance=1e-4,model_parameter_sha256='9c82d9fdcf49b6777167a6b5a2eb28598d9d352af77f27a58867ca7f8089b3a0',
        scoring='all eight attempts retained; native strict goals, recovery, lane/collision and 200-step limit unchanged; main actions never teacher-assisted',
        steering_error='offline static-clipped production teacher recomputed on each recorded full3D source state; no teacher calls in live inference; desired/applied-target errors both descriptive',
        statistics='per episode first, side means weight repeats equally; paired first min(main length) steps also reported; no survivor filtering',
        mechanism_rule='all eight ready and all four initial pairs valid required; episode-equal mean speed MAE governor <=.70*original and governor fewer than4/4 strict goals => longitudinal-error-only explanation insufficient for this DEV task',
        no_upgrade='even governor4/4 means hybrid DEV only; no visual or independent-test gate included in these8',
        time_budget=dict(native_seconds=1800,replay_seconds=600),traffic='no traffic; lights fixed green; no traffic compliance claim')
    write_json(root/'protocol.json',protocol)
    inputs=[proposal,source,root/'catalog.json',root/'protocol.json',checkpoint]
    paths=dict(map='Town02',catalog=str(root/'catalog.json'),checkpoint=str(checkpoint),allow_speed_governor=True,
        sidecar_path=str(REPO/'e2e/carla/speed_control_sidecar.py'),case_ids=[e['case'] for e in episodes],
        seeds=[e['seed'] for e in episodes],modes=[e['mode'] for e in episodes],sides=[e['side'] for e in episodes],
        conditions=[e['condition'] for e in episodes],input_paths=list(map(str,inputs)),input_sha256=list(map(digest,inputs)))
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    sources=[f for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for f in folder.glob(pattern)]+[REPO/'docs/CARLA_SPEED_CONTROL.md',*julia_environment_files(REPO/'e2e')]
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        episodes=episodes,evaluation=catalog['evaluation'],evaluation_kind='screen',allow_speed_governor=True,
        max_resets=8,max_preparation_ticks=32,max_main_steps=200,max_source_observations=1600,
        max_online_model_forwards=1600,max_camera_captures=2080,max_native_wall_seconds=1800,
        max_offline_stage_seconds=600,max_new_bytes=2147483648,max_stage_new_bytes=268435456,min_free_bytes=16106127360,
        prior_accounted_bytes=0,client=str(base/'carla-client'),julia='/home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia',
        container='juliafun-carla-speed-control-20261022',image=IMAGE,ports=[25200,25201],quality='Epic',map='Town02',
        training=0,heldout=0,published=False,uploaded=False,
        limitations='usedDEV road17; governor is explicitly hybrid,not fully learned longitudinalE2E; no visualablation or unseenroad evaluation',
        inputs={str(f):digest(f) for f in inputs+[root/'paths.toml']},sources={str(f.relative_to(REPO)):digest(f) for f in sources})
    write_json(root/'contract.json',contract);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for f in sources:
        dest=root/'source'/f.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    print(json.dumps(dict(frozen=True,resets=8,episodes=episodes,model_sha256=digest(checkpoint),training=0,heldout=0)))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--action',required=True,choices=['freeze','run']);a.add_argument('--base',default='..');a.add_argument('--output',required=True);o=a.parse_args();root=pathlib.Path(o.output).resolve()
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if o.action=='freeze':freeze(pathlib.Path(o.base).resolve(),root)
    else:run(root,policy=True,budget_root=root.parent)
