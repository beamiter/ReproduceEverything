"""Check custom WBT exports using independent NumPy parsing and ONNX Runtime."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from oracle import run


def reference(path, joint_order):
    with np.load(path, allow_pickle=False) as motion:
        if motion['fps'].tolist() != [50]:
            raise ValueError('expected 50 Hz')
        names = motion['joint_names'].tolist()
        if sorted(names) != sorted(joint_order):
            raise ValueError('wrong joint names')
        order = np.array([names.index(j) for j in joint_order])
        torso = motion['body_names'].tolist().index('torso_link')
        return np.column_stack((motion['joint_pos'][:,7+order],
                                motion['joint_vel'][:,6+order],
                                motion['body_pos_w'][:,torso,:],
                                motion['body_quat_w'][:,torso,:][:,[1,2,3,0]])).astype('<f4')


def check(npz, folder):
    record = json.loads((folder/'training.json').read_text())
    model = folder/'actor.onnx'
    if hashlib.sha256(model.read_bytes()).hexdigest() != record['actor_sha256']:
        raise ValueError('actor hash mismatch')
    onnx.checker.check_model(str(model))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
    names = json.loads(session.get_modelmeta().custom_metadata_map['dof_names'])
    expected = reference(npz,names)
    n = len(expected)
    if record['frames'] != n or hashlib.sha256(expected.tobytes()).hexdigest() != record['motion_sha256']:
        raise ValueError('motion hash mismatch')
    for t in [*range(n),n,n+5000]:
        _,measured = run(session,np.zeros(154,dtype=np.float32),t)
        if not np.array_equal(measured,expected[min(t,n-1)]):
            raise ValueError(f'incorrect reference at frame {t}')
    probes = json.loads((folder/'probes.json').read_text())
    errors = [np.max(np.abs(run(session,row['obs'],i)[0]-np.array(row['action'],np.float32)))
              for i,row in enumerate(probes)]
    if len(errors) != 12 or not np.all(np.array(errors) < 5e-5):
        raise ValueError('incorrect action outputs')
    return dict(name=record['name'],frames=n,actor_sha256=record['actor_sha256'],
                matched_reference_frames=n,end_clamp_probes=2,action_probes=len(errors),
                max_action_error=float(max(errors)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion',type=Path)
    parser.add_argument('benchmark',type=Path)
    args = parser.parse_args()
    results = [check(args.motion,args.benchmark/name) for name in ('dance_ppo','dance_fastsac')]
    print(json.dumps(results,allow_nan=False))
