"""Predefined diagnostic schedule and numerical repeatability metrics."""
import numpy as np
from camera_audit_sidecar import PROFILES,profile_overrides
def planned_runs():
    orders=[('baseline','cloudless','cloudless_no_postprocess','no_postprocess'),('no_postprocess','cloudless_no_postprocess','cloudless','baseline'),('cloudless','baseline','no_postprocess','cloudless_no_postprocess')]
    return [dict(case_id=case,profile=profile,repetition=repetition) for repetition,order in enumerate(orders,1)
            for case in (('left_center','right_center') if repetition%2 else ('right_center','left_center')) for profile in order]
def pixel_difference(a,b):
    if a.shape!=b.shape or a.dtype!=np.uint8 or b.dtype!=np.uint8:raise ValueError('equal uint8 image shapes required')
    delta=np.abs(a.astype(np.int16)-b.astype(np.int16));squared=(delta.astype(np.float64)/255)**2
    return dict(mse=float(squared.mean()),mean_abs_dn=float(delta.mean()),max_abs_dn=int(delta.max()),p99_abs_dn=float(np.percentile(delta,99)),
        changed_pixel_fraction=float(np.mean(np.any(delta!=0,axis=-1))),region_mse={name:float(squared[start:stop].mean()) for name,start,stop in [('top_0_12',0,12),('middle_12_32',12,32),('bottom_32_40',32,40)]})
def near_repeatability(pixel,mean_action,max_action):
    return pixel['mse']<=1e-5 and pixel['p99_abs_dn']<=2 and max(mean_action)<=.005 and max(max_action)<=.02
