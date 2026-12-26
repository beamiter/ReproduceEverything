"""Validate all six fine-tuned ONNX graphs against Julia forward passes."""
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

from oracle import models, run, sha256

base = Path(sys.argv[1])
rows = json.loads((base/'benchmark.json').read_text())
records = {row['name']: row for row in rows}
options = ort.SessionOptions()
options.intra_op_num_threads = options.inter_op_num_threads = 1
results = []
for name, digest, release in models():
    path = base / name / 'actor.onnx'
    onnx.checker.check_model(str(path))
    expected = records[name]['actor_sha256']
    if digest == expected or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('unchanged or incorrect actor')
    session = ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
    probes = json.loads((base/name/'probes.json').read_text())
    errors = []
    for i,row in enumerate(probes):
        action,ref = run(session,row['obs'],i*690)
        original = run(release,row['obs'],i*690)[1]
        if not np.array_equal(ref,original):
            raise ValueError('reference mismatch')
        errors.append(float(np.max(np.abs(action-np.array(row['action'],np.float32)))))
    if len(errors) != 8 or not np.all(np.array(errors)<5e-5):
        raise ValueError((name,errors))
    results.append(dict(name=name,samples=len(errors),sha256=expected,max_error=max(errors)))
if len(results) != 6:
    raise ValueError('incomplete export')
print(json.dumps(results))
