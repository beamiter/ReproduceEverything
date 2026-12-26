"""Independent reference. Run the pinned Python controllers with scripted commands."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import onnxruntime as ort

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = Path(sys.argv[1]).resolve()
HASHES = {p: h for h, p, _ in (s.split("\t") for s in (PACKAGE / "assets.tsv").read_text().splitlines())}
HAND = [f"{finger}_{j}" for finger in ("if", "mf", "rf") for j in ("mcp", "rot", "pip", "dip")]
HAND += ["th_cmc", "th_axl", "th_mcp", "th_ipl"]
GOAL = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])


def session(path, providers):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(path, opts, providers=providers)


def run(name):
    hand = name == "leap_reorient"
    src = "src/play_" + name + (".py" if hand else "_joystick.py")
    source = (ROOT / src).read_bytes()
    if hashlib.sha256(source).hexdigest() != HASHES[src]:
        raise ValueError(f"unverified source {src}")
    # Keep the exact upstream constructor, observation, control callback, reset,
    # timestep and scaling. Substitute only input devices and asset lookup.
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if getattr(node, "name", None) in ("OnnxController", "load_callback")]
    robot = {"bh": "berkeley_humanoid", "leap_reorient": "leap_hand"}.get(name, name)
    task = "manipulation" if hand else "locomotion"
    folder = ROOT / "pg/_src" / task / robot / "xmls"
    constants = SimpleNamespace(
        FEET_ONLY_FLAT_TERRAIN_XML=folder / "scene_mjx_feetonly_flat_terrain.xml",
        FEET_ONLY_ROUGH_TERRAIN_XML=folder / "scene_mjx_feetonly_rough_terrain.xml",
        CUBE_XML=folder / "scene_mjx_cube.xml", JOINT_NAMES=HAND)
    command = np.zeros(3)
    env = dict(np=np, mujoco=mujoco, rt=SimpleNamespace(InferenceSession=session),
               _ONNX_DIR=ROOT / "onnx", get_assets=lambda: None,
               Gamepad=lambda **kw: SimpleNamespace(get_command=lambda: command.copy()),
               get_qpos_ids=lambda m, names: [m.joint(j).qposadr[0] for j in names],
               get_qvel_ids=lambda m, names: [m.joint(j).dofadr[0] for j in names])
    env[robot + "_constants"] = constants
    exec(compile(tree, src, "exec"), env)
    observations = []
    cls = env["OnnxController"]
    get_obs = cls.get_obs

    def capture(self, model, data):
        observations.append(get_obs(self, model, data))
        return observations[-1]

    cls.get_obs = capture
    model, data = env["load_callback"]()
    controller = mujoco.get_mjcb_control().__self__
    frames = []
    try:
        if hand:
            data.mocap_quat[0] = GOAL
        for cmd in ([0, 0, 0], [0.38, -0.12, 0.3], [0.6, 0, 0], [0, 0, 0]):
            command[:] = cmd
            mujoco.mj_step(model, data, nstep=controller._n_substeps)
            frames.append(dict(command=[] if hand else cmd, obs=observations[-1].tolist(),
                               action=controller._last_action.tolist(), ctrl=data.ctrl.tolist(),
                               qpos=data.qpos.tolist()))
    finally:
        mujoco.set_mjcb_control(None)
    print(name, len(frames[0]["obs"]), len(frames[0]["ctrl"]), data.time, flush=True)
    return frames, env["load_callback"], command


def benchmark(load, command, hand):
    tasks = {"straight": [0.4, 0, 0], "turn": [0.3, 0, 0.35], "sidestep": [0, 0.2, 0]}
    if hand:
        tasks = {"z90": [1, 0, 0, 1], "zminus90": [1, 0, 0, -1],
                 "x90": [1, 1, 0, 0], "xminus90": [1, -1, 0, 0],
                 "y90": [1, 0, 1, 0], "yminus90": [1, 0, -1, 0]}
    runs = {}
    for name, target in tasks.items():
        model, data = load()
        try:
            controller = mujoco.get_mjcb_control().__self__
            if hand:
                goal = np.array(target) / np.linalg.norm(target)
                data.mocap_quat[0] = goal
            states = [data.qpos.copy()]
            for i in range(120 if hand else 300):
                if not hand:
                    command[:] = target if 50 <= i < 250 else 0
                mujoco.mj_step(model, data, nstep=controller._n_substeps)
                states.append(data.qpos.copy())
            q = np.stack(states)
            if hand:
                angles = 2 * np.arccos(np.clip(np.abs(q[:, -4:] @ goal), 0, 1))
                dropped = np.minimum.accumulate(q[:, -5]) < -0.05
                runs[name] = dict(min_rad=angles.min(), final_rad=angles[-1],
                                  dropped=bool(dropped[-1]), reached=bool(np.any((angles < 0.1) & ~dropped)),
                                  final_success=bool(not dropped[-1] and angles[-1] < 0.1))
            else:
                w, x, y, z = q[:, 3:7].T
                yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
                tilt = np.arccos(np.clip(1-2*(x*x+y*y), -1, 1))
                runs[name] = dict(dx=q[250, 0]-q[50, 0], dy=q[250, 1]-q[50, 1],
                                  turn=yaw[250]-yaw[50], stop_drift=np.linalg.norm(q[300, :2]-q[250, :2]),
                                  upright=bool(q[:, 2].min() > 0.5*q[0, 2] and tilt.max() < np.pi/3))
        finally:
            mujoco.set_mjcb_control(None)
    return runs


if __name__ == "__main__":
    assert mujoco.__version__ == "3.3.7"
    results, runs = {}, {}
    for robot in ("go1", "g1", "bh", "t1", "apollo", "leap_reorient"):
        results[robot], load, cmd = run(robot)
        if len(sys.argv) > 3:
            runs[robot] = benchmark(load, cmd, robot == "leap_reorient")
    Path(sys.argv[2]).write_text(json.dumps(results, separators=(",", ":"), allow_nan=False) + "\n")
    if runs:
        metadata = dict(onnxruntime=ort.__version__, mujoco=mujoco.__version__, numpy=np.__version__, runs=runs)
        Path(sys.argv[3]).write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
