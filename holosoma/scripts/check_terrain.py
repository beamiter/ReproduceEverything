"""Reconstruct the terrain and replay recorded PD targets with Python MuJoCo."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import cos, sin
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from check_motion import reference
from oracle import G1 as HOME, WBT, models, run, yaw

ROOT = Path(os.getenv('HOLOSOMA_ROOT', 'assets')) / 'src'
G1 = ROOT/'holosoma/holosoma/data/robots/g1'
CLIMB = ROOT/'holosoma_retargeting/holosoma_retargeting/demo_data/climb/mocap_climb_seq_0'
BOXES = {'box1', 'box2', 'box3'}
DT = 0.005
TOP_LOAD_N = 1.
POLICIES = ('dance_ppo', 'dance_fastsac')
REFERENCES = ('raw', 'corrected')


def scene(boxes):
    xml = ET.parse(G1/'g1_29dof.xml').getroot()
    xml.find('compiler').set('meshdir', str((G1/'meshes').resolve()))
    ET.SubElement(xml, 'option', timestep=str(DT))
    body = xml.find('worldbody')
    ET.SubElement(body, 'geom', name='floor', type='plane', size='0 0 .01', group='2')
    for box in boxes:
        theta = box['yaw']/2
        ET.SubElement(body, 'geom', type='box', name=box['name'],
                      pos=' '.join(map(str,box['center'])), size=' '.join(map(str,box['half'])),
                      group='2', quat=f'{cos(theta)} 0 0 {sin(theta)}')
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))


def check_boxes(model):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    signs = np.array(list(product([-1,1], repeat=3)))
    errors = {}
    for mesh in ET.parse(CLIMB/'box_assets.xml').findall('mesh'):
        name = mesh.get('name')
        scale = np.array(mesh.get('scale').split(), float)
        np.testing.assert_allclose(scale, 1.32/1.78, rtol=0, atol=1e-12)
        obj = CLIMB/'box_models'/Path(mesh.get('file')).name
        vertices = np.array([s.split()[1:] for s in obj.read_text().splitlines() if s.startswith('v ')],float)
        g = model.geom(name)
        corners = data.geom_xpos[g.id] + (signs*g.size) @ data.geom_xmat[g.id].reshape(3,3).T
        distances = np.linalg.norm(corners[:,None,:] - vertices*scale, axis=2)
        if distances.shape != (8,8) or len(set(distances.argmin(1))) != 8 or distances.min(1).max() > 1e-7:
            raise ValueError(f'wrong box corners for {name}')
        errors[name] = float(distances.min(1).max())
    if errors.keys() != BOXES:
        raise ValueError('expected all three climbing boxes')
    return errors


def initial_state(spawn):
    xyz = np.load(next(CLIMB.glob('*.npy')),allow_pickle=False)[0].astype(float) * (1.32/1.78)
    lateral = xyz[43] - xyz[47]
    x,y = xyz[0,:2]
    angle = np.arctan2(-lateral[0],lateral[1])
    np.testing.assert_allclose(spawn,[x,y,angle],atol=1e-12,rtol=0)
    return np.r_[x,y,.757,cos(angle/2),0.,0.,sin(angle/2),HOME,np.zeros(35)]


def foot_ids(model):
    return [[model.geom(f'{side}_foot{i}_collision').id for i in range(1,8)]
            for side in ('left','right')]


def check_reference(folder, model):
    rows = json.loads((folder/'reference.json').read_text())
    if len(rows) < 2:
        raise ValueError('expected at least two reference poses')
    data = mj.MjData(model)
    feet = foot_ids(model)
    surfaces = [model.geom(k).id for k in ('floor',*sorted(BOXES))]
    collision = (model.geom_bodyid != 0) & ((model.geom_contype | model.geom_conaffinity) != 0)
    others = set(np.flatnonzero(collision)).difference(*feet)

    def gap(geoms):
        return min((mj.mj_geomDistance(model,data,g,b,10.,None),g,b) for g in geoms for b in surfaces)

    order = [model.joint(i+1).name for i in range(29)]
    clips = {}
    result = dict(frames=len(rows))
    for motion,expected in [('raw','before'),('corrected','after')]:
        gaps = np.empty((len(rows),3))
        worst = None
        poses = np.array([r[motion] for r in rows],float)
        if poses.shape != (len(rows),36) or not np.isfinite(poses).all():
            raise ValueError(f'invalid {motion} reference')
        np.testing.assert_allclose(np.linalg.norm(poses[:,3:7],axis=1),1.,atol=1e-8,rtol=0)
        lo,hi = model.jnt_range[1:].T
        if (poses[:,7:] < lo-1e-10).any() or (poses[:,7:] > hi+1e-10).any():
            raise ValueError('G1 joint limits exceeded')
        path = folder/f'{motion}.npz'
        clips[motion] = reference(path,order)
        with np.load(path,allow_pickle=False) as archive:
            names = archive['joint_names'].tolist()
            indices = [*range(7), *(7+names.index(k) for k in order)]
            np.testing.assert_array_equal(archive['joint_pos'][:,indices],poses)
        for i,q in enumerate(poses):
            data.qpos[:] = q
            mj.mj_forward(model,data)
            dist,g,b = gap(others)
            gaps[i] = gap(feet[0])[0],gap(feet[1])[0],dist
            if dist < 0 and (worst is None or dist < gaps[worst['frame'],2]):
                worst = dict(frame=i, geom=model.geom(g).name, surface=model.geom(b).name)
        recorded = np.array([[*r[expected],r['other_'+expected]] for r in rows],float)
        np.testing.assert_allclose(gaps,recorded,atol=1e-8,rtol=0,equal_nan=False)
        result[motion] = dict(max_gap_error_m=float(np.max(np.abs(gaps-recorded))),
                              nonfoot_over_1cm_frames=int((gaps[:,2] < -.01).sum()),
                              max_nonfoot_penetration_m=max(0.,float(-gaps[:,2].min())), worst_nonfoot=worst)
        if motion == 'corrected':
            # Probe three intermediate poses per 20 ms sample interval. These
            # are kinematic interpolants and are separate from the PD replay.
            velocity = np.empty(model.nv)
            between = []
            for a,b in zip(poses,poses[1:]):
                mj.mj_differentiatePos(model,velocity,.02,a,b)
                for j in (1,2,3):
                    data.qpos[:] = a
                    mj.mj_integratePos(model,data.qpos,velocity,j*DT)
                    mj.mj_forward(model,data)
                    between.append(min(gap(geoms)[0] for geoms in (*feet,others)))
            result['between_corrected_samples'] = dict(
                probes=len(between), over_1mm=int((np.array(between) < -.001).sum()),
                worst_m=max(0.,-min(between)))
    return result,clips


def contacts(model, data, feet, boxes):
    """Aggregate once per 5 ms interval, even when several capsules touch."""
    top = 0.
    touched = set()
    for i,c in enumerate(data.contact):
        a,b = c.geom
        if a in boxes:
            sign,box,other = 1,boxes[a],b
        elif b in boxes:
            sign,box,other = -1,boxes[b],a
        else:
            continue
        if other not in feet:
            touched.add('nonfoot')
            continue
        # MuJoCo's first contact axis and contact force point towards geom[1].
        axes = c.frame.reshape(3,3)
        nz = sign*axes[0,2]
        if nz >= .99:
            force = np.empty(6)
            mj.mj_contactForce(model,data,i,force)
            top += sign*(force[:3] @ axes[:,2])
            touched.add('top')
        else:
            touched.add('side' if abs(nz) <= .01 else 'edge')
        touched.add(box)
    return touched,top


def replay(folder, case, model, release, clip, initial):
    digest,actor = release
    if case['sha256'] != digest or sha256(clip.tobytes()).hexdigest() != case['motion_sha256']:
        raise ValueError('wrong policy or motion')
    if case['requested'] != len(clip) or not 0 < case['steps'] <= len(clip) or case['start_frame'] != 0:
        raise ValueError('unexpected reference window')
    meta = actor.get_modelmeta().custom_metadata_map
    names = json.loads(meta['dof_names'])
    if names != [model.joint(i+1).name for i in range(29)] or names != [model.actuator(i).name for i in range(29)]:
        raise ValueError('incorrect joint or actuator order')
    kp,kd = (np.array(json.loads(meta[k]),float) for k in ('kp','kd'))
    scale = WBT if case['policy'] == 'dance_ppo' else 1.
    last_action = np.zeros(29)
    target_error = 0.
    data = mj.MjData(model)
    feet = set().union(*foot_ids(model))
    boxes = {model.geom(n).id:n for n in BOXES} if case['terrain']=='climb' else {}
    last_state = None
    max_error = 0.
    events,loads = [],[]
    path = (folder/case['file']).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError('recording must be inside the run directory')
    with path.open() as f:
        for t,line in enumerate(f):
            row = json.loads(line)
            x,target,y = (np.asarray(row[k],float) for k in ('x','target','next'))
            if (row['t'] != t or t >= case['steps'] or x.shape != (71,) or y.shape != (71,) or target.shape != (29,)
                    or not np.isfinite(np.r_[x,target,y]).all()):
                raise ValueError(f'invalid trace at {t}')
            if last_state is not None and not np.array_equal(x,last_state):
                raise ValueError(f'non-contiguous trace at {t}')
            # The previous network call supplies the current reference.
            ref = clip[max(0,t-1)]
            torso = Rotation.from_quat(x[[4,5,6,3]]) * Rotation.from_euler('ZXY',x[19:22])
            orient = Rotation.from_quat(ref[61:])
            if t == 0:
                np.testing.assert_allclose(x,initial,rtol=0,atol=1e-12)
                offset = Rotation.from_euler('z',yaw(torso)-yaw(orient))
            ori = (torso.inv()*offset*orient).as_matrix()[:,:2].flatten()
            obs = np.r_[last_action,x[39:42],x[7:36]-HOME,x[42:],ref[:58],ori]
            action,_ = run(actor,obs,t)
            err = np.max(np.abs(HOME+scale*np.clip(action,-100,100)-target))
            if not err <= 5e-5:
                raise ValueError(f'{path.name} step {t}: target error {err}')
            target_error = max(target_error,float(err))
            last_action = (target-HOME)/scale
            # Verify each transition from its exact input. Preserve solver warm starts.
            data.qpos[:] = x[:36]
            data.qvel[:] = x[36:]
            if t == 0:
                mj.mj_forward(model,data)
            for _ in range(4):
                data.ctrl[:] = kp*(target-data.qpos[7:]) - kd*data.qvel[6:]
                mj.mj_step(model,data)
                touch,load = contacts(model,data,feet,boxes)
                events.append(touch)
                loads.append(load)
            actual = np.r_[data.qpos,data.qvel]
            err = float(np.max(np.abs(actual-y)))
            if not err <= 1e-8:
                raise ValueError(f"{case['file']} step {t}: maximum state error {err}")
            max_error = max(max_error,err)
            q = actual[3:7]/np.linalg.norm(actual[3:7])
            fell = actual[2] < .38 or 1-2*(q[1]**2+q[2]**2) < .3
            if fell and t+1 != case['steps']:
                raise ValueError(f'continued after a fall at {t}')
            last_state = y
    if (not events or len(events) != 4*case['steps'] or fell != case['fell']
            or (not fell and case['steps'] != len(clip))):
        raise ValueError('wrong trace length or terminal status')

    # The force returned by mj_step pertains to the beginning of the substep.
    def first(flags):
        return next((i*DT for i,v in enumerate(flags) if v),None)

    loaded = np.array(loads) > TOP_LOAD_N
    return dict(policy=case['policy'], terrain=case['terrain'], reference=case['reference'],
                steps=case['steps'], fell=bool(fell), max_state_error=max_error, max_target_error=target_error,
                boxes_touched=sorted(BOXES & set.union(*events)),
                first_contact_s=first(BOXES & e for e in events),
                first_nonfoot_contact_s=first('nonfoot' in e for e in events),
                side_substeps=sum('side' in e for e in events),
                edge_substeps=sum('edge' in e for e in events), top_substeps=sum('top' in e for e in events),
                first_top_load_s=first(loaded), loaded_s=float(loaded.sum()*DT),
                peak_top_force_n=float(max(loads)), top_impulse_ns=float(sum(loads)*DT))


def support_control(model, boxes, actor):
    """Positive control only. Start standing on each box and hold the home joint targets."""
    meta = actor.get_modelmeta().custom_metadata_map
    kp,kd = (np.array(json.loads(meta[k]),float) for k in ('kp','kd'))
    feet = set().union(*foot_ids(model))
    weight = float(model.body_mass.sum()*abs(model.opt.gravity[2]))
    loads = {}
    for box in boxes:
        data = mj.MjData(model)
        name = box['name']
        collider = {model.geom(name).id:name}
        x,y,z = box['center']
        data.qpos[:3] = [x,y,z + box['half'][2] + .757]
        data.qpos[7:] = HOME
        mj.mj_forward(model,data)
        samples = []
        for i in range(100):
            data.ctrl[:] = kp*(HOME-data.qpos[7:]) - kd*data.qvel[6:]
            mj.mj_step(model,data)
            if i >= 40:
                samples.append(contacts(model,data,feet,collider)[1])
        loads[name] = float(np.mean(samples))
        if not .95*weight < loads[name] < 1.05*weight:
            raise ValueError(f'expected a standing load on {name}, got {loads[name]} N')
    return dict(weight_n=weight, mean_top_load_n=loads, interval_s=[.2,.5])


def check(folder):
    report = json.loads((folder/'terrain.json').read_text())
    boxes = report['boxes']
    if len(boxes) != 3 or {b['name'] for b in boxes} != BOXES:
        raise ValueError('missing boxes or cases')
    scenes = {'flat':scene([]), 'climb':scene(boxes)}
    expected = set(product(POLICIES, scenes, REFERENCES))
    trials = [(c['policy'],c['terrain'],c['reference']) for c in report['cases']]
    if len(trials) != len(expected) or set(trials) != expected:
        raise ValueError('expected all eight policy, terrain and motion combinations')
    initial = initial_state(report['spawn'])
    errors = check_boxes(scenes['climb'])
    stats,clips = check_reference(folder,scenes['climb'])
    if report['frames'] != stats['frames'] or report['physics_hz'] != 200 or report['policy_hz'] != 50:
        raise ValueError('incorrect reference length or sample rates')
    actors = {p:(digest,actor) for p,digest,actor in models() if p in POLICIES}
    cases = [replay(folder,c,scenes[c['terrain']],actors[c['policy']],clips[c['reference']],initial)
             for c in report['cases']]
    control = support_control(scenes['climb'],boxes,actors['dance_ppo'][1])
    return dict(corner_error_m=errors, reference=stats, dt_s=DT, top_load_threshold_n=TOP_LOAD_N,
                standing_control=control, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    print(json.dumps(check(parser.parse_args().folder), allow_nan=False))
