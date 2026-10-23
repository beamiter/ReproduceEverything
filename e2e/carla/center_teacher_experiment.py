#!/usr/bin/env python3
"""Six clean TRAIN teacher episodes, gated by center state and full footprint."""
import argparse,copy,csv,json,math,pathlib,random,shutil,signal,subprocess,sys
from ready_experiment import REPO,digest,write_json,verified_contract
from safety_event_experiment import run
from ready_sidecar import ReadyEnvironment


class CenterTeacherEnvironment(ReadyEnvironment):
    MAX_RESETS=6
    def __init__(self,args,carla,manifest,output,**kwargs):
        count=manifest.get('quality_max_resets',6)
        if count not in (4,6):raise ValueError('explicit4/6teacher quality allocation')
        self.MAX_RESETS=count
        super().__init__(args,carla,manifest,output,**kwargs)
    def teacher_step(self):
        self.gate.require_main(self.last_snapshot.frame)
        if self.main_steps>=200 or self.latest_metrics['terminal']:raise ValueError('200 main cap or terminal')
        self.phase='control';self.main_steps+=1;self.action_index=self.main_steps;return self.advance(())


def freeze(root,road,policy,client,version='v1'):
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('new empty output required')
    source=road/'train-catalog.json';catalog=json.loads(source.read_text());cases=[]
    for side in ('left','right'):
        base=next(c for c in catalog['cases'] if c['road_kind']==side and c['id'].endswith('_center'))
        for letter,(offset,yaw) in zip('abc',[(-.10,-1.),(0.,0.),(.10,1.)]):
            cases.append(dict(copy.deepcopy(base),id='train_center_'+side+'_'+letter,initial_offset_m=0.,initial_yaw_deg=0.,target_offset_m=offset,target_yaw_deg=yaw if version=='v1' else 0.,probe_spawn_s=2.5 if version=='v1' else 3.5,bounded_landing=version=='v3',probe_stage='early',probe_heading='negative',readiness_profile='center',side=side))
    random.Random(976000).shuffle(cases);catalog['cases']=cases;write_json(root/'catalog.json',catalog)
    inputs=[source,root/'catalog.json',policy/'catalog.json',policy/'native-analysis.json'];sources=list((REPO/'e2e/carla').glob('*.py'))+[REPO/'docs/CARLA_CENTER_TEACHER.md',REPO/'docs/CARLA_CENTER_CURRICULUM_V2.md',REPO/'docs/CARLA_CENTER_LANDING_V3.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),version='center_teacher_quality_'+version,
        cases=[c['id'] for c in cases],seeds=list(range(976101,976107)) if version=='v1' else list(range(986101,986107)) if version=='v2' else list(range(996101,996107)),max_resets=6,max_preparation_ticks=32,max_main_steps=200,
        readiness='new center task:cte[-.15,.15],heading[-.03,.03],same speed[2.75,3.25]/pose/progress;3free;allphysicalbottom and native-detector-flat corners in expectedOpenDRIVElane. Original recovery thresholds untouched',
        acceptance='ALL6 teacher goalsuccess,zero lane/collision/safetyfailure;otherwise no training. Quality gate is not model driving',
        source='new real TRAIN observations on originalTRAIN roads,new actor/sensor resets;no DEV/heldout frames copied. Labels=currentRGB->staticdesired teacher;rate-limited actual separately recorded',
        future_learning='only after qualitypass freeze actual sample manifest/limited matched learning protocol;no training auto-start inside this collector',
        old_policy=str(policy),old_footprint_analysis='apply same native model3 asset bounding box to recorded old ready transforms;maptruth analysis only,not new policy input;no old results rewritten',
        client=str(client),container='juliafun-carla-center-teacher-'+version+'-20261022',max_new_bytes=2147483648,min_free_bytes=16106127360,max_native_wall_seconds=600,space_accounting='entire task evidence folder plus owned container and20MiBlogreserve',
        training=0,policy_forwards=0,heldout=0,inputs={str(p):digest(p) for p in inputs},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print('Frozen6TRAINteacher resets,<=32prep+200main;center/fullfootprint gate,0models',flush=True)


def collect(root):
    plan=verified_contract(root)
    if (root/'collection').exists():raise ValueError('already collected')
    sys.path.insert(0,plan['client']);import carla
    from sidecar import parse_args
    args=parse_args(['--port','25200','--exclusive','--expected-map',plan.get('map','Town01'),'--timeout','25']);catalog=json.loads((root/'catalog.json').read_text());out=root/'collection';out.mkdir();env=None;results=[];samples=0
    try:
        env=CenterTeacherEnvironment(args,carla,catalog,out/'telemetry',prep_ticks=32,rollin_deadline=28);env.activate()
        with (out/'frames.csv').open('w') as frames,(out/'control.csv').open('w') as controls:
            frames.write('file,speed,steer,throttle,brake,source_frame,target_frame,episode\n')
            controls.write('file,source_frame,target_frame,episode,raw_steer,raw_throttle,raw_brake,desired_steer,desired_throttle,desired_brake,recommended_steer,recommended_throttle,recommended_brake,previous_actual,requested_steer,requested_throttle,requested_brake,executed_steer,executed_throttle,executed_brake,driver,source_sha256\n')
            for ep,(case,seed) in enumerate(zip(plan['cases'],plan['seeds']),1):
                frame=env.reset_route(seed,case,'collect');ready=dict(env.preparation_result);steps=0
                if ep==1 and plan.get('old_policy'):
                    old=pathlib.Path(plan['old_policy']);old_cases={c['id']:c for c in json.loads((old/'catalog.json').read_text())['cases']};old_results=json.loads((old/'native-analysis.json').read_text())['episodes'];proof=[]
                    for e in old_results:
                        if e['mode']!='normal':continue
                        d=old/'collection/telemetry'/('episode'+str(e['episode']));r=json.loads((d/'ready.json').read_text());f=next(f for f in map(json.loads,(d/'frames.jsonl').read_text().splitlines()) if f['frame']==r['final']['frame']);p=f['vehicle_pose'];t=carla.Transform(carla.Location(*p['location']),carla.Rotation(pitch=p['rotation_deg'][0],yaw=p['rotation_deg'][1],roll=p['rotation_deg'][2]));proof.append(dict(case=e['case'],source_ready_frame=f['frame'],footprint=env.map_footprint(t,old_cases[e['case']]),provenance='new native same model3 box applied to old measured3D transform;not literally oldbox measurement'))
                    write_json(root/'old-policy-footprints.json',proof)
                if env.gate.ready:
                    for step in range(1,201):
                        if env.latest_metrics['terminal']:break
                        info=env.teacher_info();source=frame;assert info[14]==frame[0]
                        frame=env.teacher_step();assert frame[0]==source[0]+1 and max(abs(a-b) for a,b in zip(env.applied_control,info[6:9]))<1e-9
                        name=f'episode{ep}-frame{source[0]}.rgb';(out/name).write_bytes(source[-1]);raw=info[:3];desired=info[3:6];recommended=info[6:9];previous=info[10]
                        import numpy as np
                        actual_tensor=(np.frombuffer(source[-1],np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)).tobytes(order='F');import hashlib
                        frames.write(','.join(map(str,(name,source[4],*recommended,source[0],frame[0],ep)))+'\n');controls.write(','.join(map(str,(name,source[0],frame[0],ep,*raw,*desired,*recommended,previous,*raw,*env.applied_control,'teacher',hashlib.sha256(actual_tensor).hexdigest())))+'\n');frames.flush();controls.flush();samples+=1;steps=step
                results.append(dict(episode=ep,case=case,seed=seed,ready=env.gate.ready,side=env.case['side'],teacher_steps=steps,terminal=env.latest_metrics['terminal'],route_s=env.latest_metrics['s'],recovery_time=env.latest_metrics['recovery_time'],collisions=len(env.collisions),lane_invasions=len(env.invasions)))
                write_json(root/'results.json',results);print(json.dumps(results[-1]),flush=True)
        metadata=dict(format=1,backend='carla',version='0.9.16',split=plan.get('logical_split','train'),map=plan.get('map','Town01'),width=64,height=40,samples=samples,scenario_ids=plan['cases'],episode_commands=[env.cases[c]['command'] for c in plan['cases']],label_semantics='current RGB/speed/nav -> teacher static desired;actual bounded controls separately aligned',control_contract='dual-target-v1',results=results)
        metadata['episode_initial_steering']=[]
        for ep in range(1,len(results)+1):
            d=out/'telemetry'/('episode'+str(ep));ready=json.loads((d/'ready.json').read_text());f=next(f for f in map(json.loads,(d/'frames.jsonl').read_text().splitlines()) if f['frame']==ready['final']['frame']);metadata['episode_initial_steering'].append(f['applied_before_capture'][0])
        text='\n'.join(k+' = '+json.dumps(v) for k,v in metadata.items() if k!='results')+'\n'
        for result in results:text+='\n[[results]]\n'+'\n'.join(k+' = '+json.dumps(v) for k,v in result.items())+'\n'
        (out/'dataset.toml').write_text(text)
    finally:
        if env is not None:env.close()


def audit(root):
    from ready_gate import ReadyGate,readiness_failures
    from sidecar import clipped_control,bounded_control
    plan=verified_contract(root,archived_sources=True);results=json.loads((root/'results.json').read_text());out=root/'collection';rows=list(csv.DictReader((out/'frames.csv').open()));controls=list(csv.DictReader((out/'control.csv').open()));assert len(results)==plan['max_resets'] and len(rows)==len(controls)<=plan['max_resets']*200
    catalog={c['id']:c for c in json.loads((root/'catalog.json').read_text())['cases']};captures=prep_ticks=0
    for r in results:
        folder=out/'telemetry'/('episode'+str(r['episode']));fs=list(map(json.loads,(folder/'frames.jsonl').read_text().splitlines()));ps=list(map(json.loads,(folder/'preparation.jsonl').read_text().splitlines()));ready=json.loads((folder/'ready.json').read_text());assert len(fs)==28+len(ps)+r['teacher_steps'] and len(ps)<=32 and r['teacher_steps']<=200
        gate=ReadyGate(32)
        for p in ps:
            fail=readiness_failures(p['measured'],catalog[r['case']],ready['settled']);gate.observe(p['measured']['frame'],fail,p['phase']=='verify');assert gate.ready==p['ready'] and fail==p['failures']
        assert gate.ready==r['ready'] and (r['ready'] or r['teacher_steps']==0)
        for f in fs:
            assert digest(folder/f['raw_file'])==f['raw_bgra_sha256'] and digest(folder/f['rgb_file'])==f['decoded_rgb_sha256'] and f['frame']==f['world_frame'] and not f['external_dynamic_actors']
        captures+=len(fs);prep_ticks+=len(ps)
    for row,c in zip(rows,controls):
        assert all(row[k]==c[k] for k in ('file','episode','source_frame','target_frame')) and int(c['target_frame'])==int(c['source_frame'])+1
        triple=lambda prefix:tuple(float(c[prefix+k]) for k in ('steer','throttle','brake'))
        for a,b in ((triple('desired_'),clipped_control(triple('raw_'))),(triple('recommended_'),bounded_control(triple('raw_'),float(c['previous_actual']),.05)),(triple('executed_'),triple('recommended_'))):assert max(abs(x-y) for x,y in zip(a,b))<1e-9
    cleanup=json.loads((out/'telemetry/session-cleanup.json').read_text());assert cleanup==dict(resets=plan['max_resets'],actors_remaining=0,settings_restored=True,weather_restored=True)
    accepted=all(r['ready'] and r['terminal']==1 and not r['collisions'] and not r['lane_invasions'] for r in results)
    value=dict(accepted=accepted,status='teacher_quality_passed' if accepted else 'teacher_quality_failed_stop_learning',results=results,counts=dict(resets=plan['max_resets'],source_observations=len(rows),camera_captures=captures,preparation_ticks=prep_ticks),policy_forwards=0,training=0,heldout=0,cleanup=cleanup,limits='teacher quality only;not model recovery or generalization;partition='+plan.get('logical_split','train'))
    write_json(root/'analysis.json',value);print(json.dumps(value),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['freeze','run','collect','audit']);p.add_argument('--output',required=True);p.add_argument('--road');p.add_argument('--policy');p.add_argument('--client');p.add_argument('--version',choices=['v1','v2','v3'],default='v1');a=p.parse_args();root=pathlib.Path(a.output).resolve();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    if a.action=='freeze':freeze(root,*[pathlib.Path(getattr(a,k)).resolve() for k in ('road','policy','client')],a.version)
    elif a.action=='collect':collect(root)
    elif a.action=='audit':audit(root)
    else:run(root,collector='center_teacher_experiment.py',audit_fn=audit,budget_root=root.parent)
