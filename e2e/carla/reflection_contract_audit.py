#!/usr/bin/env python3
"""Read-only reflection/teacher contract audit; no CARLA import or optimization."""
import argparse, copy, csv, hashlib, json, math, pathlib, shutil, subprocess
import numpy as np
try:
    import tomllib
except ImportError:
    import tomli as tomllib
from identifiability_audit import Sources, teacher
from route_scenarios import project, angle
from sidecar import clipped_control, bounded_control

REPO = pathlib.Path(__file__).resolve().parents[2]


def digest(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(p, value): p.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')


def reflect_scene(case, frame):
    """Virtual reflection about world Y=0, not a newly rendered CARLA scene."""
    c, f = copy.deepcopy(case), copy.deepcopy(frame)
    for p in c['points']:
        p['y'] = -p['y']; p['yaw'] = -p['yaw']
    c['command'] = 4-c['command']
    f['vehicle_pose']['location'][1] *= -1
    rotation = f['vehicle_pose']['rotation_deg']
    rotation[1] *= -1; rotation[2] *= -1  # pitch unchanged; yaw/roll odd
    f['vehicle_velocity'][1] *= -1
    return c, f


def signed_geometry(case, frame, previous_s):
    x,y,_=frame['vehicle_pose']['location']
    _,s,heading=project(case['points'],x,y,previous_s)
    a,_=min(zip(case['points'],case['points'][1:]),key=lambda ab:abs((ab[0]['s']+ab[1]['s'])/2-s))
    return s,-(x-a['x'])*math.sin(heading)+(y-a['y'])*math.cos(heading),angle(math.radians(frame['vehicle_pose']['rotation_deg'][1])-heading)


def independent_rgb(p):
    """File is row-major H,W,RGB; model is column-major W,H,RGB Float32."""
    raw=pathlib.Path(p).read_bytes()
    if len(raw)!=64*40*3: raise ValueError('wrong original RGB byte count')
    pixels=np.frombuffer(raw,np.uint8).reshape(40,64,3)
    x=pixels.transpose(1,0,2).astype(np.float32)/np.float32(255)
    mirrored=pixels[:,::-1,:].transpose(1,0,2).astype(np.float32)/np.float32(255)
    return x,mirrored


def freeze(base, root):
    if root.exists(): raise ValueError('preserve evidence; use new output')
    if shutil.disk_usage(base).free<15*1024**3: raise RuntimeError('15GiB free-space gate')
    old=base/'carla-reflection-evidence/run-v1';data=base/'carla-causal-history-evidence/run-v1'
    source=json.loads((data/'records.json').read_text());assert len(source)==552
    paths=tomllib.loads((old/'paths.toml').read_text())
    models=[dict(name='initializer',path=paths['checkpoint'],projected=False),
            dict(name='identity_control',path=str(old/'fits/identity_control/diagnostic-policy.jls'),projected=False),
            dict(name='reflection',path=str(old/'fits/reflection/diagnostic-policy.jls'),projected=True)]
    root.mkdir(parents=True)
    protocol=dict(version='reflection_contract_audit_v1',base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        fixed_TRAIN=512,fixed_used_DEV=40,models=models,
        checks=['independent RGB/BGRA and horizontal-axis decoding','navigation 1left/2straight/3right swap',
            'virtual full geometry/heading/cte/teacher/limited-control reflection','raw-original and raw-mirrored action decomposition',
            'independent post-tanh projection versus production','checkpoint saved outputs and training/inference identity'],
        decision='interface bug only if independent reference differs from production or frozen labels; component errors alone are learning observations',
        targets='same frozen desired clipped teacher steering and signed throttle-minus-brake; no new labels for optimization',
        transform='pixel column x->W-1-x; speed even; command1<->3; steer/heading/signedcte odd; drive/progress even; controller previous steer odd only in virtual teacher audit',
        caution='virtual geometry and mirrored pixels are counterfactual; no assumption that RHT scene/lighting/rendering has a physical mirrored partner',
        max_base_CNN_batch_calls=60,max_wall_seconds=600,max_new_bytes=64*1024**2,min_free_bytes=15*1024**3,
        gradients=0,optimizer_steps=0,training=0,new_CARLA=0,heldout=0,pushed=False,uploaded=False)
    write(root/'protocol.json',protocol)
    src=Sources();inputs={data/'records.json',old/'paths.toml',old/'fits/summary.toml',old/'protocol.json',root/'protocol.json'}
    inputs.update(pathlib.Path(f) for f in paths['input_paths'])
    for m in models:inputs.add(pathlib.Path(m['path']))
    records=[];max_label=max_raw_mirror=max_limited=max_geometry=max_recorded_geometry=0.
    mounts=set()
    for row in source:
        stage,ep=row['episode'].rsplit(':',1);stage=pathlib.Path(stage);ep=int(ep)
        info,ready,frames,previous=src.episode(stage,ep);frame=frames[row['frame']]
        catalog=json.loads(src.track(stage/'catalog.json').read_text())
        reset=json.loads(src.track(stage/f'collection/telemetry/episode{ep}/reset.json').read_text())
        case=next(c for c in catalog['cases'] if c['id']==reset['case'])
        prev=previous[row['frame']];raw=teacher(case,catalog,info,frame,prev);desired=clipped_control(raw)
        previous_steer=frame['applied_before_capture'][0]
        mcase,mframe=reflect_scene(case,frame);mraw=teacher(mcase,catalog,info,mframe,prev);mdesired=clipped_control(mraw)
        limited=bounded_control(raw,previous_steer,.05);mlimited=bounded_control(mraw,-previous_steer,.05)
        max_label=max(max_label,abs(desired[0]-row['steer']),abs(desired[1]-desired[2]-row['drive']))
        max_raw_mirror=max(max_raw_mirror,abs(raw[0]+mraw[0]),abs(raw[1]-mraw[1]),abs(raw[2]-mraw[2]))
        max_limited=max(max_limited,abs(limited[0]+mlimited[0]),abs(limited[1]-mlimited[1]),abs(limited[2]-mlimited[2]))
        g=signed_geometry(case,frame,prev);mg=signed_geometry(mcase,mframe,prev)
        max_geometry=max(max_geometry,abs(g[0]-mg[0]),abs(g[1]+mg[1]),abs(angle(g[2]+mg[2])))
        max_recorded_geometry=max(max_recorded_geometry,abs(g[0]-frame['route']['s']),abs(g[1]-frame['route']['signed_cte']),abs(angle(g[2]-frame['route']['signed_heading'])))
        rgb=src.track(row['rgb_files'][-1]);x,mx=independent_rgb(rgb)
        tensor_hash=hashlib.sha256(x.tobytes(order='F')).hexdigest();assert tensor_hash==row['current_tensor_sha256']
        folder=stage/f'collection/telemetry/episode{ep}';bgra=src.track(folder/frame['raw_file']);a=np.frombuffer(bgra.read_bytes(),np.uint8).reshape(40,64,4)
        assert a[:,:,:3][:,:,::-1].copy().tobytes()==rgb.read_bytes()
        assert row['command']==case['command']==2 and abs(row['speed']-frame['ground_speed'])<1e-5
        mounts.add(json.dumps(frame['nominal_mount'],sort_keys=True))
        records.append(dict(role=row['role'],slot=row['slot'],side=row['side'],driver=row['driver'],episode=row['episode'],frame=row['frame'],
            rgb_file=str(rgb),tensor_sha256=tensor_hash,mirror_tensor_sha256=hashlib.sha256(mx.tobytes(order='F')).hexdigest(),
            speed=row['speed'],command=row['command'],steer=row['steer'],drive=row['drive'],
            raw_teacher_steer=raw[0],desired_teacher_steer=desired[0],limited_teacher_steer=limited[0],previous_steer=previous_steer,
            s=g[0],cte=g[1],heading=g[2],virtual_mirror_raw=mraw[0],virtual_mirror_desired=mdesired[0],virtual_mirror_limited=mlimited[0]))
    assert max_label<1e-6 and max_raw_mirror<1e-10 and max_limited<1e-10 and max_geometry<1e-10 and max_recorded_geometry<1e-6
    with (root/'records.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    write(root/'geometry-proof.json',dict(samples=len(records),label_max_delta=max_label,teacher_raw_mirror_max_delta=max_raw_mirror,
        limited_control_mirror_max_delta=max_limited,geometry_mirror_max_delta=max_geometry,recorded_geometry_max_delta=max_recorded_geometry,
        mounts=list(map(json.loads,mounts)),all_navigation=2,virtual_not_new_scene=True))
    pulse=base/'carla-recovery-evidence/DIAGNOSTIC_SUMMARY.json';inputs.add(pulse)
    old_pulses=json.loads(pulse.read_text())['transport'];assert all(p['sign']*p['final_yaw_delta']>0 for p in old_pulses)
    write(root/'historical-sign-proof.json',dict(old_not_rerun=True,source=str(pulse),transport=old_pulses))
    inputs.update(src.files);inputs.update([root/'records.csv',root/'geometry-proof.json',root/'historical-sign-proof.json'])
    model_paths=dict(names=[m['name'] for m in models],checkpoints=[m['path'] for m in models],records=str(root/'records.csv'),data=str(data),previous_fit=str(old/'fits'),
        input_paths=list(map(str,sorted(inputs))),input_sha256=[digest(f) for f in sorted(inputs)])
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in model_paths.items())+'\n')
    files=[REPO/'e2e/reflection_policy.jl',REPO/'e2e/run_carla_reflection_audit.jl',REPO/'e2e/test_carla_reflection_audit.jl',pathlib.Path(__file__),REPO/'e2e/carla/test_reflection_contract_audit.py']
    write(root/'contract.json',dict(inputs={str(f):digest(f) for f in sorted(inputs|{root/'paths.toml'})},sources={str(f.relative_to(REPO)):digest(f) for f in files}))
    for f in files:
        d=root/'source'/f.relative_to(REPO);d.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,d)
    print((root/'geometry-proof.json').read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',default='..');p.add_argument('--output',required=True);a=p.parse_args()
    freeze(pathlib.Path(a.base).resolve(),pathlib.Path(a.output).resolve())
