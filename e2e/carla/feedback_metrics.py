"""Offline diagnostic audit. Truth/teacher data never feeds the RGB policy."""
import csv,hashlib,math,pathlib,statistics
from sidecar import bounded_control
MODES=('normal','black','frozen','shuffle','speed_only','fixed','teacher_shadow','action_replay','teacher_pulse')
ASSISTED={'teacher_shadow','action_replay','teacher_pulse'}
def driver_for(mode,step):
    if mode not in MODES or step<=0:raise ValueError('invalid schedule')
    if mode=='teacher_shadow':return 'teacher'
    if mode=='action_replay':return 'recorded'
    if mode=='teacher_pulse':return 'recorded' if step<=30 else 'teacher' if step<=50 else 'policy'
    return mode if mode in ('fixed','speed_only') else 'policy'
def pure_visual_result(row):return row['mode'] in ('normal','black','frozen','shuffle') and not row['assisted']
def read_trace(folder):
    with (pathlib.Path(folder)/'trace.csv').open() as f:return list(csv.DictReader(f))
def compare_prefix(a,b,limit=None):
    n=min(len(a),len(b),limit if limit is not None else max(len(a),len(b)))
    if not n:return dict(frames=0,available=False)
    state=('source_s','source_cte','source_heading','speed','next_s','next_cte','next_heading','next_speed')
    controls=tuple(p+k for p in ('requested_','executed_') for k in ('steer','throttle','brake'))
    delta=lambda keys:max(abs(float(x[k])-float(y[k])) for x,y in zip(a[:n],b[:n]) for k in keys)
    images=sum(x['source_sha256']==y['source_sha256'] for x,y in zip(a[:n],b[:n]))
    return dict(frames=n,available=True,max_state_proxy_difference=delta(state),max_control_difference=delta(controls),equal_camera_frames=images,
        observed_state_proxies_equal=delta(state)<=1e-6,controls_equal=delta(controls)<=1e-6,observations_equal=images==n and delta(('speed',))==0,
        caveat='Recorded 2D route/pose/speed proxies, not a complete simulator hidden-state equivalence proof.')
def audit_episode(folder,row,reference):
    import numpy as np
    folder=pathlib.Path(folder);rows=read_trace(folder);prior=0.;target=None;response=None;seen=set();changed=0;teacher_count=recorded_count=0
    if len(rows)!=row['steps'] or not rows:raise ValueError('trace length mismatch')
    for i,r in enumerate(rows,1):
        for k,v in r.items():
            if k not in ('driver','source_sha256','policy_sha256') and not math.isfinite(float(v)):raise ValueError('nonfinite diagnostic value')
        if int(r['step'])!=i or int(r['command'])!=2 or r['driver']!=driver_for(row['mode'],i):raise ValueError('driver/step/intent mismatch')
        source,next_frame=int(r['source_frame']),int(r['target_frame'])
        if next_frame!=source+1 or (target is not None and source!=target) or abs(float(r['target_time'])-float(r['source_time'])-.05)>1e-5:raise ValueError('frame/time mismatch')
        if abs(float(r['previous'])-prior)>1e-6:raise ValueError('previous ledger mismatch')
        if response is not None and any(abs(float(r[k])-v)>1e-5 for k,v in zip(('source_s','source_cte','source_heading','speed'),response)):raise ValueError('response/source mismatch')
        triple=lambda p:tuple(float(r[p+k]) for k in ('steer','throttle','brake'))
        policy=triple('policy_');request=triple('requested_');executed=triple('executed_');raw=triple('teacher_raw_')
        nn=(float(r['raw_network_steer']),float(r['raw_network_drive']))
        expected=(max(-.7,min(.7,nn[0])),max(0,min(.6,nn[1])),max(0,min(1,-nn[1])))
        if max(abs(a-b) for a,b in zip(policy,expected))>1e-6:raise ValueError('network/request mapping mismatch')
        if r['driver']=='teacher':wanted=raw;teacher_count+=1
        elif r['driver']=='recorded':wanted=tuple(float(reference[i-1]['requested_'+k]) for k in ('steer','throttle','brake'));recorded_count+=1
        elif r['driver']=='policy':wanted=policy
        elif r['driver']=='fixed':wanted=(0,.2,0)
        else:
            drive=.7*(3-float(r['speed']));wanted=(0,max(0,min(.6,drive)),max(0,min(1,-drive)))
        if max(abs(a-b) for a,b in zip(request,wanted))>1e-5 or max(abs(a-b) for a,b in zip(executed,bounded_control(request,prior,.05)))>1e-5:raise ValueError('driver/submission mismatch')
        if abs(float(r['teacher_desired'])-max(-.7,min(.7,raw[0])))>1e-6 or abs(float(r['teacher_recommended'])-bounded_control(raw,prior,.05)[0])>1e-6:raise ValueError('teacher target mismatch')
        rawbytes=(folder/('source'+str(i).zfill(5)+'.rgb')).read_bytes();source_image=np.frombuffer(rawbytes,np.uint8).reshape(40,64,3)
        with (folder/('frame'+str(i).zfill(5)+'.ppm')).open('rb') as f:
            if f.readline()!=b'P6\n' or f.readline()!=b'64 40\n' or f.readline()!=b'255\n':raise ValueError('camera header')
            image=np.frombuffer(f.read(),np.uint8).reshape(40,64,3)
        sha=lambda x:hashlib.sha256((x.astype(np.float32)/np.float32(255)).transpose(2,0,1).tobytes()).hexdigest()
        if sha(source_image)!=r['source_sha256'] or sha(image)!=r['policy_sha256']:raise ValueError('pixel tensor mismatch')
        seen.add(r['policy_sha256']);changed+=r['source_sha256']!=r['policy_sha256']
        if row['mode']=='black' and np.any(image):raise ValueError('black intervention failed')
        if row['mode'] not in ('black','frozen','shuffle') and changed:raise ValueError('unexpected image change')
        prior=executed[0];target=next_frame;response=tuple(float(r[k]) for k in ('next_s','next_cte','next_heading','next_speed'))
    if row['mode'] in ('black','frozen') and len(seen)!=1:raise ValueError('constant image intervention failed')
    if row['mode']=='shuffle' and changed!=len(rows):raise ValueError('shuffle did not reach policy')
    if teacher_count!=row['teacher_steps'] or recorded_count!=row['recorded_steps'] or row['assisted']!=(row['mode'] in ASSISTED):raise ValueError('assistance accounting mismatch')
    moving=[r for r in rows if float(r['speed'])>1]
    return dict(frames=len(rows),changed_frames=changed,teacher_steps=teacher_count,recorded_steps=recorded_count,
        moving_shadow_steer_mae=statistics.mean(abs(float(r['teacher_desired'])-float(r['policy_steer'])) for r in moving) if moving else None)
