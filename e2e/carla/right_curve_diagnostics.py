"""Collect-only frame/action audit; evaluation truth is not a policy input."""
import csv,hashlib,math,pathlib,statistics
from sidecar import bounded_control

def first_divergence(rows,threshold=.05,hold=5):
    for i in range(len(rows)-hold+1):
        if all(float(r['speed'])>1 and abs(float(r['static_desired'])-float(r['predicted_steer']))>=threshold for r in rows[i:i+hold]):return int(rows[i]['step'])
    return None

def audit_trace(folder):
    import numpy as np
    folder=pathlib.Path(folder)
    with (folder/'trace.csv').open() as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('empty diagnostic trace')
    prior=0.;last_target=None;last_response=None
    for row in rows:
        source,target=int(row['source_frame']),int(row['target_frame'])
        if target!=source+1 or (last_target is not None and source!=last_target):raise ValueError('frame gap')
        if abs(float(row['previous'])-prior)>1e-6:raise ValueError('stale actuator ledger')
        if last_response is not None and any(abs(float(row[a])-b)>1e-5 for a,b in zip(('source_s','source_cte','source_heading','speed'),last_response)):raise ValueError('response/source mismatch')
        request=tuple(float(row['requested_'+k]) for k in ('steer','throttle','brake'))
        executed=tuple(float(row['executed_'+k]) for k in ('steer','throttle','brake'))
        if max(abs(a-b) for a,b in zip(bounded_control(request,prior,.05),executed))>1e-5:raise ValueError('submission mismatch')
        raw=float(row['raw_desired']);desired=float(row['static_desired'])
        if abs(desired-max(-.7,min(.7,raw)))>1e-6 or abs(float(row['recommended'])-bounded_control((raw,0,0),prior,.05)[0])>1e-6:raise ValueError('teacher target mismatch')
        rawbytes=(folder/('frame'+row['step'].zfill(5)+'.rgb')).read_bytes()
        pixels=np.frombuffer(rawbytes,np.uint8).reshape(40,64,3).transpose(1,0,2).astype(np.float32)/np.float32(255)
        sha=hashlib.sha256(pixels.tobytes(order='F')).hexdigest()
        if sha!=row['source_sha256'] or sha!=row['policy_sha256']:raise ValueError('pixel mismatch')
        if int(row['command'])!=2:raise ValueError('unexpected turn-direction command')
        prior=executed[0];last_target=target;last_response=tuple(float(row[k]) for k in ('next_s','next_cte','next_heading','next_speed'))
    moving=[r for r in rows if float(r['speed'])>1]
    return dict(frames=len(rows),moving_frames=len(moving),moving_steer_mae=statistics.mean(abs(float(r['static_desired'])-float(r['predicted_steer'])) for r in moving) if moving else None,
        first_sustained_divergence_step=first_divergence(rows),rate_limited_frames=sum(abs(float(r['requested_steer'])-float(r['executed_steer']))>1e-5 for r in rows),amplitude_saturated_frames=sum(abs(float(r['requested_steer']))>=.69999 for r in rows))
