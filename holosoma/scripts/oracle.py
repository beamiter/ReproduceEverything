"""Independent offline reference. Requires numpy, scipy and onnxruntime only here."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
G1 = np.array([-.312, 0, 0, .669, -.363, 0]*2 + [0]*3 + [.2,.2,0,.6,0,0,0, .2,-.2,0,.6,0,0,0])
T1 = np.array([0,0,.2,-1.35,0,-.5,0,0,0,.2,1.35,0,.5,0,0,0,0] + [-.2,0,0,.4,-.25,0]*2)
A, B, C, D = .547546465219, .350661466378, .438577313919, .074500870329
WBT = np.array([A,B,A,B,C,C]*2 + [A,C,C] + ([C]*5+[D,D])*2, np.float32)


def models():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    for path in sorted((ROOT/'models').rglob('*.onnx')):
        algo, robot, *suffix = path.stem.split('_')
        name = ('dance' if 'dancing' in suffix else robot) + '_' + algo
        yield name, sha256(path.read_bytes()).hexdigest(), ort.InferenceSession(
            str(path), options, providers=['CPUExecutionProvider'])


def run(model, obs, t):
    inputs = {model.get_inputs()[0].name: np.array(obs, np.float32)[None]}
    if len(model.get_inputs()) == 2:
        inputs['time_step'] = np.array([[t]], np.float32)
    a, *motion = model.run(None, inputs)
    return a[0], np.concatenate(motion, axis=1)[0] if motion else None


def golden(name, digest, model):
    n = model.get_inputs()[0].shape[-1]
    frames = 6774 if name.endswith('fastsac') else 6574
    rng = np.random.default_rng(938)
    rows = []
    for i, t in enumerate([0, 1, 33, 157, 2637, frames-2, frames-1, frames+4]):
        obs = (rng.normal(size=n)*i/20).astype(np.float32)
        a, ref = run(model, obs, t)
        rows.append(dict(t=t, obs=obs.tolist(), action=a.tolist(),
                         motion=None if ref is None else ref.tolist()))
    return dict(policy=name, sha256=digest, rows=rows)


def yaw(rot):
    m = rot.as_matrix()
    return np.arctan2(m[1,0],m[0,0])


def audit(path, name, digest, model):
    """Reassemble observations from measured states. Feed the same actions back to avoid drift."""
    dance = name.startswith('dance')
    g1 = not name.startswith('t1')
    base = G1 if g1 else T1
    if dance:
        scale = WBT if name.endswith('ppo') else np.float32(1)
        _, ref = run(model, np.zeros(154), 0)
    else:
        scale = np.float32(.25)
    prev = np.zeros(29)
    phase = 0
    errors = np.zeros(4)
    count = 0
    with path.open() as trace:
        for line in trace:
            row = json.loads(line)
            t = row['t']
            if t != count:
                raise ValueError('missing frame')
            count += 1
            state = np.array(row['x'])
            rot = Rotation.from_quat(state[[4,5,6,3]])
            q, omega, dq = state[7:36], state[39:42], state[42:]
            if dance:
                torso = rot * Rotation.from_euler('ZXY', q[12:15])
                target = Rotation.from_quat(ref[61:])
                if t == 0:
                    offset = Rotation.from_euler('z', yaw(torso)-yaw(target))
                ori = (torso.inv() * offset * target).as_matrix()[:, :2].flatten()
                obs = np.r_[prev, omega, q-base, dq, ref[:58], ori]
            else:
                x, y, w = row['cmd']
                if np.hypot(x,y) < .01 and abs(w) < .01:
                    phase = -1
                    angles = [np.pi,np.pi]
                else:
                    phase = (phase+1) % 50
                    angles = np.pi*np.array([phase/25, phase/25+1])
                gravity = rot.inv().apply([0.,0.,-1.])
                obs = np.r_[prev, omega*(.25 if g1 else 1.), w,x,y,np.cos(angles),
                            q-base, dq*(.05 if g1 else .1), gravity, np.sin(angles)]
            a, ref = run(model, row['obs'], t)
            prev = np.array(row['action'], np.float32)
            err = lambda x: np.max(np.abs(x))
            ref_err = 0
            if dance:
                data = row['ref']
                measured = np.concatenate([data[k] for k in ('joint_pos','joint_vel','ref_pos_xyz','ref_quat_xyzw')])
                ref_err = err(ref - measured.astype(np.float32))
            errors = np.maximum(errors, [err(obs.astype(np.float32)-np.array(row['obs'], np.float32)),
                                          err(a-prev),err((base+scale*a)-row['target']),ref_err])
    expected = {'dance_ppo': 6574, 'dance_fastsac': 6774}.get(name, 700)
    if count != expected or not np.all(errors <= [2e-6,5e-5,5e-5,0]):
        raise ValueError((name, count, errors))
    return dict(policy=name, sha256=digest, frames=count, max_obs=errors[0],
                max_action=errors[1], max_target=errors[2], max_motion=errors[3])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', nargs='?', type=Path, help='directory from evaluate.jl, omit for fixed fixtures')
    args = parser.parse_args()
    results = []
    for name, digest, model in models():
        if args.traces:
            results.append(audit(args.traces/(name+'.jsonl'), name, digest, model))
        else:
            results.append(golden(name, digest, model))
    if len(results) != 6:
        raise ValueError('incomplete model set')
    print(json.dumps(dict(onnxruntime=ort.__version__, results=results),allow_nan=False))
