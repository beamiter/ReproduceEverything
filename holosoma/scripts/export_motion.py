"""Convert bounded G1 qpos to a 50 Hz Holosoma whole-body motion archive."""
import argparse
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp


def convert(path, root, fps, check=False):
    summary = json.loads((path/'retarget.json').read_text())
    poses = np.fromfile(path/'qpos.f64', dtype='<f8').reshape(-1,36)
    if len(poses) != summary['frames'] or fps <= 0 or not np.isfinite(poses).all():
        raise ValueError('invalid qpos trajectory or frame rate')
    # Upstream climbing preprocessing keeps every fourth sample, then plays at 30 Hz.
    source = poses[::4]
    t = np.arange(len(source)) / fps
    grid = np.arange(int(np.floor(t[-1]*50))+1) / 50
    if len(grid) < 3:
        raise ValueError('motion too short')
    q = interp1d(t,source,axis=0)(grid)
    r = Slerp(t,Rotation.from_quat(source[:,[4,5,6,3]]))(grid)
    q[:,3:7] = r.as_quat()[:,[3,0,1,2]]
    for i in range(1,len(q)):
        if np.dot(q[i,3:7],q[i-1,3:7]) < 0:
            q[i,3:7] *= -1
    xml = root/'src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml'
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    if (model.nq,model.nv,model.nbody) != (36,35,51):
        raise ValueError('expected the 51-body G1 retargeting model')
    actuation = root/'src/holosoma/holosoma/data/robots/g1/scenes/scene_g1_29dof_wbt_plane.xml'
    ctrl = mj.MjModel.from_xml_path(str(actuation))
    names = [model.joint(i).name for i in range(1,model.njnt)]
    original = [ctrl.joint(i).name for i in range(1,ctrl.njnt)]
    q[:,7:] = q[:,[7+original.index(name) for name in names]]
    dofs = [model.body(i).name for i in range(model.nbody)]
    v = np.empty((len(q),35))
    pos = np.empty((len(q),51,3))
    quat = np.empty((len(q),51,4))
    velocity = np.empty((len(q),51,6))
    for i,pose in enumerate(q):
        a,b = max(0,i-1),min(i+1,len(q)-1)
        mj.mj_differentiatePos(model,v[i],(b-a)/50,q[a],q[b])
        data.qpos[:] = pose
        data.qvel[:] = v[i]
        mj.mj_forward(model,data)
        pos[i],quat[i] = data.xpos,data.xquat
        for j in range(model.nbody):
            mj.mj_objectVelocity(model,data,mj.mjtObj.mjOBJ_BODY,j,velocity[i,j],0)
    for x in (q,v,pos,quat,velocity):
        if not np.isfinite(x).all():
            raise ValueError('invalid converted motion')
    if not np.allclose(np.linalg.norm(quat,axis=2),1):
        raise ValueError('non-unit reference quaternion')
    arrays = dict(fps=[50], joint_pos=q, joint_vel=v, body_pos_w=pos,
                  body_quat_w=quat, body_lin_vel_w=velocity[:,:,3:],
                  body_ang_vel_w=velocity[:,:,:3], joint_names=names, body_names=dofs)
    result = dict(frames=len(q), bodies=model.nbody, seconds=grid[-1], fps=50)
    target = path/'climb_g1.npz'
    if check:
        errors = {}
        with np.load(target, allow_pickle=False) as actual:
            if set(actual.files) != set(arrays):
                raise ValueError('unexpected NPZ fields')
            for key, expected in arrays.items():
                x = actual[key]
                if isinstance(expected, list):
                    np.testing.assert_array_equal(x, expected)
                    continue
                if x.shape != expected.shape or x.dtype != expected.dtype:
                    raise ValueError(f'unexpected layout for {key}')
                if key == 'body_quat_w':
                    # q and -q represent the same orientation.
                    x = x * np.where((x*expected).sum(-1,keepdims=True) < 0, -1., 1.)
                np.testing.assert_allclose(x, expected, rtol=0, atol=1e-9)
                errors[key] = float(np.max(np.abs(x-expected)))
        result['max_abs_error'] = errors
    else:
        with target.open('xb') as f:
            np.savez_compressed(f, **arrays)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path',type=Path)
    ap.add_argument('--fps',type=float,default=30,help='rate after taking every fourth frame')
    ap.add_argument('--check', action='store_true', help='verify an existing Julia export instead of writing')
    args = ap.parse_args()
    convert(args.path,Path(os.getenv('HOLOSOMA_ROOT','assets')),args.fps,args.check)
