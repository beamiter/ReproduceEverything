"""Verify the Julia retarget using MuJoCo's Python body poses and parsed joint limits."""
import json
import os
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

root = Path(os.getenv('HOLOSOMA_ROOT', 'assets')) / 'src'
path = Path(sys.argv[1])
summary = json.loads((path/'retarget.json').read_text())
source = root/'holosoma_retargeting/holosoma_retargeting/demo_data/climb/mocap_climb_seq_0'
human = np.load(next(source.glob('*.npy')),allow_pickle=False).astype(float)
positions = np.fromfile(path/'qpos.f64',dtype='<f8').reshape(-1,36)
model = mj.MjModel.from_xml_path(str(root/'holosoma/holosoma/data/robots/g1/scenes/scene_g1_29dof_wbt_plane.xml'))
d = mj.MjData(model)
assert len(positions) == len(human) == summary['frames'] == 2801
assert np.all((model.jnt_range[1:,0] <= positions[:,7:]) & (positions[:,7:] <= model.jnt_range[1:,1]))
assert np.allclose(np.linalg.norm(positions[:,3:7],axis=1),1)
bodies = [side+'_'+part+'_link' for group in [('hip_pitch','knee','ankle_roll','ankle_roll'),
                                             ('shoulder_roll','elbow','wrist_yaw')]
          for side in ('left','right') for part in group]
ids = [model.body(name).id for name in bodies]
diff = []
for pose, points in zip(positions,human):
    d.qpos[:] = pose
    mj.mj_kinematics(model,d)
    actual = d.xpos[ids].copy()
    for i in (3,7):
        actual[i] += d.xmat[ids[i]].reshape(3,3) @ [.12,0,-.035]
    targets = points[[43,44,45,46,47,48,49,50,6,7,8,25,26,27]]*(1.32/1.78)
    diff.append(np.linalg.norm(actual-targets,axis=1))
error = float(np.mean(diff))
assert abs(error-summary['mpjpe']) < 1.e-10
print(json.dumps(dict(frames=len(diff),mpjpe=error,joint_violations=0)))
