#!/usr/bin/env python3
"""One predeclared multiple-road TRAIN comparison;strict independent map/road gates."""
import argparse,copy,json,pathlib,random,shutil,subprocess,signal
from state_probe_experiment import REPO,digest,write_json,run as policy_run
from safety_event_experiment import run as teacher_run
from center_teacher_experiment import audit as teacher_audit
from multiroad_catalog import build,validate


def snapshot(root,plan,inputs):
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_MULTIROAD.md',REPO/'docs/CARLA_MULTIROAD_SUPPLEMENT.md']
    plan.update(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),inputs={str(p):digest(p) for p in inputs},sources={str(p.relative_to(REPO)):digest(p) for p in sources});write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)


def freeze(root,base,client,preparation_version='v1',reuse_study=None):
    if root.exists():raise ValueError('new empty study required')
    physical=base/'carla-multiroad-evidence/physical-faults-v2/analysis.json';assert json.loads(physical.read_text())['accepted']
    checkpoint=base/'carla-ready-evidence/center-learning-v2/fits/fresh/diagnostic-policy.jls';assert digest(checkpoint)=='00727d52ee032069dbddca0a395981e766776b732387dc08cfc8059fa87a2113'
    refpath=base/'carla-ready-evidence/center-train-v3/catalog.json';ref=json.loads(refpath.read_text());inventory={t:base/'carla-road-evidence'/(t+'-tail-inventory.json') for t in ('Town01','Town02')};inv={t:json.loads(p.read_text()) for t,p in inventory.items()}
    catalogs=dict(train=build(inv['Town01'],ref,[20,22],'multi_train'),development=build(inv['Town02'],ref,[17,10],'multi_dev'),test=build(inv['Town01'],ref,[11,19],'multi_test'));calibration=None
    if preparation_version=='v2':
        calibration=base/'carla-multiroad-evidence/prepare-calibration-v1/analysis.json';assert json.loads(calibration.read_text())['accepted']
        for c in catalogs.values():
            for case in c['cases']:
                if case['road_kind']!='straight':case['probe_spawn_s']=2.5
    elif preparation_version!='v1':raise ValueError('preparation version')
    sets=validate(**catalogs)
    root.mkdir(parents=True)
    for role,c in catalogs.items():write_json(root/(role+'-catalog.json'),c)
    def episodes(catalog,seed,repeat,modes,order):
        out=[];n=0
        for c in catalog['cases']:
            for rep in range(repeat):
                used=seed+n;n+=1
                for m in modes:out.append(dict(case=c['id'],side=c['side'],condition=c['condition'],mode=m,seed=used,repeat=rep+1))
        random.Random(order).shuffle(out);return out
    prior=sum(p.stat().st_size for f in ('carla-ready-evidence','carla-unseen-evidence') for p in (base/f).rglob('*') if p.is_file())+20*1024**2
    p=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),version='bounded_multiroad_'+preparation_version,preparation_version=preparation_version,preparation_change='v2only curvesnominal3.5->2.5,straight3.5,all readiness/score thresholds unchanged',preparation_calibration=None if calibration is None else str(calibration),physical_gate=str(physical),checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
        client=str(client),julia='/home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia',base=str(base),physical_splits=sets,
        role_caveats='Town02DEV independent and avoids prior protected holdouts;futureTown01road11 historical researchDEV/tail0 oldsingle-road exposure disclosed,not researcher-blind selection;old frames/scores never optimize or pick epochs',
        teacher_seeds=dict(train=list(range(1201101,1201105)),development=list(range(1203101,1203105)),test=list(range(1204101,1204105))),learner_seeds=list(range(1202101,1202105)),
        data=dict(train_teacher_resets=4,train_learner_resets=4,teacher_source_min_per_route=48,learner_source_min_per_route=16,unique_per_arm=512,shared_old_teacher=256,candidate_new_routes_teacher_each=48,candidate_new_routes_learner_each=16,
            exposure_if800=dict(control_old_road13_each_direction=25600,candidate_old_road13_each_direction=12800,candidate_each_new_route=6400,candidate_new_teacher_each_route=4800,candidate_new_learner_each_route=1600)),
        optimization=dict(initialization='same12/12weights,independent fresh Adam',architecture='unchanged RGB+speed/command CNN',loss='unchanged .5steerMSE+.02driveMSE staticdesired',lr=.0003,batchsize=64,order_seed=1209001,max_updates_each=800,max_shared_seconds=180,max_exposure_each=51200),
        development_episodes=episodes(catalogs['development'],1206101,2,['normal'],1206000),visual_episodes=episodes(catalogs['development'],1206201,1,['normal','black','frozen','shuffle','speed_only','fixed'],1206200),test_episodes=episodes(catalogs['test'],1207101,2,['normal'],1207000),
        gates=dict(teacher='4/4ready/fullfootprint+strictgoals,zero collision/lane/timeout',learner='4ready,>=16unique source images/route,zero collision,allsource/label/control hashes/replay;all failures retained',
            screen='each8/8normal strictgoals,no safety events;selectfresh ifpass elsecontrolifpass elseSTOP',visual='4/4normal;left/right curve normalcompletion>=bothsimple+.2,and black/frozen/shuffle0/1eachcurve;straight reported without vision-benefit claim',test='onlyafterDEV+visual+testteacher gates;8/8normal strictgoals,no test-led tuning'),
        max_preparation_ticks=32,max_main_steps=200,prior_accounted_bytes=prior,max_new_bytes=2147483648,min_free_bytes=16106127360,training_started=False,old_test_images_used=False,pushed=False,uploaded=False)
    extra=[]
    if reuse_study is not None:
        if preparation_version!='v2':raise ValueError('supplement reuses passed v2preparation only')
        if (reuse_study/'learning').exists():raise ValueError('no previously optimized study may be supplemented')
        for role in catalogs:
            assert digest(root/(role+'-catalog.json'))==digest(reuse_study/(role+'-catalog.json'))
        reused={role:str(quality(reuse_study,role)) for role in ('train','development')};base_learner=reuse_study/'learner-train';outcome=json.loads((base_learner/'outcome.json').read_text());analysis=json.loads((base_learner/'native-analysis.json').read_text())
        assert outcome['status']=='bounded_complete' and all(x['exit']==0 for x in outcome['stages']) and not analysis['accepted'] and analysis['unique_images']['right']==10 and all(r['ready'] and r['collisions']==0 for r in analysis['results'])
        p.update(version='bounded_multiroad_v3_fixed_right_supplement',reused_quality_stages=reused,reused_learner_stage=str(base_learner),supplement_right=True,supplement_offsets=[0.,-.05],supplement_seeds=[1202201,1202202],new_native_collection_limits=dict(teacher=0,learner=2),supplement_stop='atmost2newrightresets,total16unique right learner inputs across balanced3episodes(6/5/5);if insufficient stop,no additionalcollection or training')
        p['data'].update(train_learner_resets=6,reused_learner_resets=4,new_learner_resets=2,right_learner_sampling='uniform temporal per episode,3independentresets,sorted episode quotas6/5/5;not independent frames')
        extra=[reuse_study/'protocol.json',reuse_study/'stopped.json',base_learner/'outcome.json',base_learner/'native-analysis.json',base_learner/'replay/proof.toml',*[pathlib.Path(v)/'analysis.json' for v in reused.values()],*[pathlib.Path(v)/'native-extra-certificate.json' for v in reused.values()]]
    write_json(root/'protocol.json',p);(root/'protocol.sha256').write_text(digest(root/'protocol.json')+'\n');snapshot(root,dict(stage='master_frozen',**p),[root/'protocol.json',refpath,*inventory.values(),checkpoint,physical,*([] if calibration is None else [calibration]),*[root/(role+'-catalog.json') for role in catalogs],*extra])
    print(json.dumps(dict(frozen=True,splits=sets,new_teacher_train=0 if reuse_study else 4,new_learner_train=2 if reuse_study else 4,unique_each=512,updates_each_max=800,DEV_normal_each=8,DEV_visual_max=24,test_max=8)),flush=True)


def protocol(root):
    assert digest(root/'protocol.json')==(root/'protocol.sha256').read_text().strip();p=json.loads((root/'protocol.json').read_text());assert digest(p['checkpoint'])==p['checkpoint_sha256'] and json.loads(pathlib.Path(p['physical_gate']).read_text())['accepted'];return p


def quality(root,role):
    p=protocol(root);stage=pathlib.Path(p['reused_quality_stages'][role]) if role in p.get('reused_quality_stages',{}) else root/('teacher-'+role)
    if not json.loads((stage/'analysis.json').read_text())['accepted'] or not (stage/'native-extra-certificate.json').exists():raise ValueError('teacher quality/certificate required: '+role)
    return stage


def freeze_teacher(root,role):
    p=protocol(root)
    if role in p.get('reused_quality_stages',{}):raise ValueError('quality stage explicitly reused;no additional teacher resets')
    if role=='test':
        if not json.loads((root/'learning/visual/native-analysis.json').read_text())['accepted']:raise ValueError('visual gate required before future test')
    stage=root/('teacher-'+role)
    if stage.exists():raise ValueError('already frozen')
    stage.mkdir();shutil.copy2(root/(role+'-catalog.json'),stage/'catalog.json');catalog=json.loads((stage/'catalog.json').read_text())
    plan=dict(cases=[c['id'] for c in catalog['cases']],seeds=p['teacher_seeds'][role],max_resets=4,max_main_steps=200,max_preparation_ticks=32,logical_split='train' if role=='train' else 'diagnostic',map=catalog['map'],client=p['client'],container='juliafun-carla-multi-teacher-'+role+'-20261023',prior_accounted_bytes=p['prior_accounted_bytes'],max_new_bytes=2147483648,min_free_bytes=16106127360,training=0,heldout=int(role=='test'))
    snapshot(stage,plan,[root/'protocol.json',stage/'catalog.json',pathlib.Path(p['physical_gate'])]);print('Frozen teacher',role,4,flush=True)


def freeze_learner(root):
    p=protocol(root);t=quality(root,'train');quality(root,'development');supplement=p.get('supplement_right',False);stage=root/('learner-supplement' if supplement else 'learner-train')
    if stage.exists():raise ValueError('already frozen')
    stage.mkdir();c=json.loads((root/'train-catalog.json').read_text());c.update(purpose='train_center_dagger',dagger_max_resets=4)
    if supplement:
        original=next(case for case in c['cases'] if case['side']=='right');cases=[]
        for letter,offset in zip('ab',p['supplement_offsets']):
            case=copy.deepcopy(original);case.update(id=original['id']+'_extra_'+letter,training_route_id=original['id'],target_offset_m=offset);cases.append(case)
        c.update(cases=cases,dagger_max_resets=2)
    else:
        for case in c['cases']:case['target_offset_m']=.05 if case['lane']<0 else -.05
    write_json(stage/'catalog.json',c);inputs=[root/'protocol.json',t/'analysis.json',t/'native-extra-certificate.json',stage/'catalog.json',pathlib.Path(p['checkpoint'])]
    paths=dict(catalog=str(stage/'catalog.json'),checkpoint=p['checkpoint'],case_ids=[x['id'] for x in c['cases']],seeds=p['supplement_seeds'] if supplement else p['learner_seeds'],input_paths=list(map(str,inputs)),input_sha256=[digest(x) for x in inputs]);(stage/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    plan=dict(max_resets=2 if supplement else 4,min_source_observations_per_episode=5 if supplement else 16,min_unique_per_side=10 if supplement else 16,case_ids=paths['case_ids'],seeds=paths['seeds'],max_main_steps=200,map='Town01',client=p['client'],julia=p['julia'],container='juliafun-carla-multi-learner-'+('supplement' if supplement else 'train')+'-20261023',prior_accounted_bytes=p['prior_accounted_bytes'],training=0,heldout=0)
    snapshot(stage,plan,inputs+[stage/'paths.toml']);print('Frozen',plan['max_resets'],'TRAIN learner resets,staticdesiredlabels,max200steps;final perroute16unique unchanged',flush=True)


def select(root):
    study=root/'learning';path=study/'selection.json'
    if path.exists():raise ValueError('selection fixed')
    reports={a:json.loads((study/('screen-'+a)/'native-analysis.json').read_text()) for a in ('control','fresh')};arm='fresh' if reports['fresh']['accepted'] else 'control' if reports['control']['accepted'] else None
    value=dict(selected=arm,rule='predefined fresh8/8elsecontrol8/8elseSTOP,no test-led changes',checkpoint_sha256={a:digest(study/'fits'/a/'diagnostic-policy.jls') for a in reports},development={a:reports[a]['summary'] for a in reports});write_json(path,value);print(json.dumps(value),flush=True)


def freeze_evaluation(root,phase,arm):
    p=protocol(root);study=root/'learning';assert json.loads((study/'training-outcome.json').read_text())['exit']==0;inputs=[root/'protocol.json',study/'contract.json',study/'fits/summary.toml']
    if phase=='screen':
        if arm not in ('control','fresh'):raise ValueError('arm required')
        name='screen-'+arm;kind='screen';role='development';episodes=p['development_episodes']
    else:
        selection=json.loads((study/'selection.json').read_text());arm=selection['selected']
        if arm is None:raise ValueError('development failed;no release')
        assert digest(study/'fits'/arm/'diagnostic-policy.jls')==selection['checkpoint_sha256'][arm];inputs.append(study/'selection.json');name=phase
        if phase=='visual':kind='multiroad_visual';role='development';episodes=p['visual_episodes']
        elif phase=='test':
            assert json.loads((study/'visual/native-analysis.json').read_text())['accepted'];t=quality(root,'test');inputs +=[study/'visual/native-analysis.json',t/'analysis.json'];kind='test';role='test';episodes=p['test_episodes']
        else:raise ValueError('phase')
    stage=study/name
    if stage.exists():raise ValueError('already frozen')
    stage.mkdir();c=json.loads((root/(role+'-catalog.json')).read_text());count=len(episodes);c['study_max_resets']=count;write_json(stage/'catalog.json',c);checkpoint=study/'fits'/arm/'diagnostic-policy.jls';inputs +=[stage/'catalog.json',checkpoint]
    paths=dict(map=c['map'],catalog=str(stage/'catalog.json'),checkpoint=str(checkpoint),case_ids=[e['case'] for e in episodes],seeds=[e['seed'] for e in episodes],modes=[e['mode'] for e in episodes],sides=[e['side'] for e in episodes],conditions=[e['condition'] for e in episodes],sidecar_path=str(REPO/'e2e/carla'/('ready_policy_sidecar.py' if count==24 else 'study_policy_sidecar.py')),input_paths=list(map(str,inputs)),input_sha256=[digest(x) for x in inputs]);(stage/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    plan=dict(evaluation_kind=kind,arm=arm,episodes=episodes,evaluation=c['evaluation'],max_resets=count,max_source_observations=count*200,max_online_model_forwards=sum(e['mode'] in ('normal','black','frozen','shuffle') for e in episodes)*200,max_camera_captures=count*260,
        map=c['map'],client=p['client'],julia=p['julia'],container='juliafun-carla-multi-'+name+'-20261023',prior_accounted_bytes=p['prior_accounted_bytes'],training=0,heldout=int(phase=='test'),limitations='map-qualified independentDEV,Town01futureevaluation historical research exposure disclosed;no dynamictraffic,low speed,teacher startup;all failures retained')
    snapshot(stage,plan,inputs+[stage/'paths.toml']);print('Frozen',name,arm,count,c['map'],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--action',required=True,choices=['freeze','teacher-freeze','teacher-run','learner-freeze','learner-run','data-freeze','train','eval-freeze','eval-run','select']);a.add_argument('--output',required=True);a.add_argument('--base');a.add_argument('--client');a.add_argument('--reuse-study');a.add_argument('--preparation-version',choices=['v1','v2'],default='v1');a.add_argument('--role',choices=['train','development','test']);a.add_argument('--phase',choices=['screen','visual','test']);a.add_argument('--arm',choices=['control','fresh']);o=a.parse_args();root=pathlib.Path(o.output).resolve();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if o.action=='freeze':freeze(root,pathlib.Path(o.base).resolve(),pathlib.Path(o.client).resolve(),o.preparation_version,None if o.reuse_study is None else pathlib.Path(o.reuse_study).resolve())
    elif o.action=='teacher-freeze':freeze_teacher(root,o.role)
    elif o.action=='teacher-run':teacher_run(root/('teacher-'+o.role),collector='center_teacher_experiment.py',audit_fn=teacher_audit,budget_root=root.parent)
    elif o.action=='learner-freeze':freeze_learner(root)
    elif o.action=='learner-run':policy_run(root/('learner-supplement' if protocol(root).get('supplement_right') else 'learner-train'),policy=True,budget_root=root.parent,program='e2e/run_carla_center_dagger.jl',audit_script='e2e/carla/analyze_center_dagger.py')
    elif o.action=='data-freeze':
        from multiroad_dataset import freeze as freeze_data;freeze_data(root)
    elif o.action=='train':
        from center_learning_experiment import train;train(root/'learning')
    elif o.action=='select':select(root)
    elif o.action=='eval-freeze':freeze_evaluation(root,o.phase,o.arm)
    else:policy_run(root/'learning'/('screen-'+o.arm if o.phase=='screen' else o.phase),policy=True,budget_root=root.parent)
