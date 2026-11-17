"""Optional model smoke test: python -m pip install mujoco==4.0.1; python this_file.py."""
from pathlib import Path
import numpy as np
import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parents[1]/'assets/g1_tendon_primitive.xml'))
data = mujoco.MjData(model)
mujoco.mj_forward(model,data)
assert model.nq == model.nv == 4
assert np.max(np.abs(data.efc_pos[:2])) < 1e-12
reference_lengths = data.ten_length[:2].copy()
for _ in range(1000):
    mujoco.mj_step(model,data)
    assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
print({'mujoco':mujoco.__version__, 'steps':1000, 'qpos0_rod_lengths_m':reference_lengths.tolist(),
       'final_qpos':data.qpos.tolist(), 'note':'smoke test, not a stability or hardware guarantee'})
