#!/usr/bin/env python3
"""Summarize a fixed-input diagnostic; never claim offline error is driving success."""
import argparse,csv,itertools,json,pathlib
import numpy as np
from sensitivity_data import REGIONS,digest

def sign(x):return np.where(np.asarray(x)>.02,1,np.where(np.asarray(x)<-.02,-1,0))
def distribution(values):
    x=np.asarray(values,dtype=float)
    if not len(x):return dict(n=0)
    return dict(n=len(x),mean=float(x.mean()),p50=float(np.median(x)),p90=float(np.percentile(x,90)),p99=float(np.percentile(x,99)),maximum=float(x.max()))
def correlation(a,b):
    if np.std(a)==0 or np.std(b)==0:return None
    return float(np.corrcoef(a,b)[0,1])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contract',required=True);p.add_argument('--predictions',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    contract=pathlib.Path(a.contract).resolve();root=contract.parent;plan=json.loads(contract.read_text());assert digest(root/'samples.csv')==plan['samples_sha256']
    for path,h in plan['inputs'].items():assert digest(path)==h,path
    out=pathlib.Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):p.error('output must be empty')
    read=lambda path:list(csv.DictReader(path.open()))
    samples=read(root/'samples.csv');meta={r['id']:r for r in samples};predroot=pathlib.Path(a.predictions);pred={r['id']:{k:float(v) for k,v in r.items() if k!='id'} for r in read(predroot/'predictions.csv')}
    assert len(pred)==960
    images={i:np.frombuffer(pathlib.Path(r['image']).read_bytes().split(b'\n',3)[3],np.uint8).reshape(40,64,3) for i,r in meta.items()}
    normal={}
    for profile in plan['profiles']:
        for case in plan['cases']:
            for time in ['all','moving',1,2,3,4]:
                ids=[i for i,r in meta.items() if r['case']==case and r['profile']==profile and (time=='all' or time=='moving' and float(r['speed'])>.5 or str(r['time_bin'])==str(time))]
                raw=np.array([pred[i]['raw_steer'] for i in ids]);desired=np.array([float(meta[i]['teacher_desired']) for i in ids]);recommended=np.array([float(meta[i]['teacher_recommended']) for i in ids])
                normal[f'{profile}/{case}/{time}']=dict(samples=len(ids),raw_steer=distribution(raw),signed_error=distribution(raw-desired),absolute_desired_error=distribution(np.abs(raw-desired)),absolute_recommended_error=distribution(np.abs(np.clip(raw,-.7,.7)-recommended)),wrong_sign=int(np.sum(sign(raw)*sign(desired)==-1)))
    noise={}
    for profile in plan['profiles']:
        for case in plan['cases']:
            for time in ['all','moving',1,2,3,4]:
                groups=[[r for r in samples if r['case']==case and r['profile']==profile and int(r['step'])==step] for step in range(1,41)]
                groups=[g for g in groups if time=='all' or time=='moving' and float(g[0]['speed'])>.5 or str(g[0]['time_bin'])==str(time)]
                std=[];bias=[];spread=[];flip=0
                for g in groups:
                    x=np.array([pred[r['id']]['raw_steer'] for r in g]);y=float(g[0]['teacher_desired']);assert all(abs(float(r['teacher_desired'])-y)<1e-5 for r in g)
                    std.append(np.std(x));bias.append(abs(x.mean()-y));spread.append(np.ptp(x));flip+=int(any(sign(x[i])*sign(x[j])==-1 for i,j in itertools.combinations(range(3),2)))
                noise[f'{profile}/{case}/{time}']=dict(states=len(groups),repeat_std=distribution(std),repeat_range=distribution(spread),mean_prediction_bias=distribution(bias),bias_exceeds_repeat_range=int(np.sum(np.array(bias)>np.array(spread))),states_with_repeat_sign_flip=flip)
    replacements=[]
    for row in read(predroot/'replacements.csv'):
        i,j=row['source'],row['donor'];r=meta[i];base=pred[i]['raw_steer'];value=float(row['raw_steer']);full=pred[j]['raw_steer'];start,stop=REGIONS[row['region']]
        delta=(images[i][start:stop].astype(float)-images[j][start:stop])/255.;target=float(r['teacher_desired'])
        replacements.append(dict(**row,profile=r['profile'],case=r['case'],step=int(r['step']),time_bin=int(r['time_bin']),moving=float(r['speed'])>.5,pixel_mse=float(np.mean(delta**2)),base_steer=base,full_donor_steer=full,delta_steer=value-base,delta_drive=float(row['raw_drive'])-pred[i]['raw_drive'],full_delta_steer=full-base,desired_error_before=abs(base-target),desired_error_after=abs(value-target),sign_flip=bool(sign(base)*sign(value)==-1)))
    region={}
    for profile in plan['profiles']:
        for case in plan['cases']:
            for name in REGIONS:
                for time in ['all','moving',1,2,3,4]:
                    rs=[r for r in replacements if r['profile']==profile and r['case']==case and r['region']==name and (time=='all' or time=='moving' and r['moving'] or time==r['time_bin'])]
                    delta=[abs(r['delta_steer']) for r in rs];full=[abs(r['full_delta_steer']) for r in rs]
                    region[f'{profile}/{case}/{name}/{time}']=dict(pairs=len(rs),pixel_mse=distribution([r['pixel_mse'] for r in rs]),absolute_steer_change=distribution(delta),absolute_drive_change=distribution([abs(r['delta_drive']) for r in rs]),sign_flips=sum(r['sign_flip'] for r in rs),pixel_action_pearson=correlation([r['pixel_mse'] for r in rs],delta),full_donor_delta_pearson=correlation([r['full_delta_steer'] for r in rs],[r['delta_steer'] for r in rs]),desired_error_change=distribution([r['desired_error_after']-r['desired_error_before'] for r in rs]),fraction_error_improved=float(np.mean([r['desired_error_after']<r['desired_error_before'] for r in rs])))
    occlusions={}
    for case in plan['cases']:
        for name in [*REGIONS,'all']:
            rows=[r for r in read(predroot/'occlusions.csv') if meta[r['id']]['case']==case and r['region']==name and float(meta[r['id']]['speed'])>.5]
            change=[float(r['raw_steer'])-pred[r['id']]['raw_steer'] for r in rows]
            errors=[abs(float(r['raw_steer'])-float(meta[r['id']]['teacher_desired'])) for r in rows]
            occlusions[f'{case}/{name}/moving']=dict(samples=len(rows),absolute_steer_change=distribution(np.abs(change)),desired_error=distribution(errors),sign_flips=int(sum(sign(float(r['raw_steer']))*sign(pred[r['id']]['raw_steer'])==-1 for r in rows)))
    maximum=sorted(replacements,key=lambda r:abs(r['delta_steer']),reverse=True)[:12]
    result=dict(source_classification=plan['source_classification'],normal=normal,repeat_variation_vs_bias=noise,regional_counterfactual=region,black_counterfactual=occlusions,maximum_cases=maximum,fits=0,native_runs=0,heldout=0,warning='all entries from already-used development diagnostic; dependent frames/pairs; offline counterfactuals cannot identify unique real-world cause or driving success')
    (out/'metrics.json').write_text(json.dumps(result,indent=2,default=lambda x:bool(x))+'\n')
    with (out/'replacements.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(replacements[0]));w.writeheader();w.writerows(replacements)
    print(json.dumps({k:v for k,v in noise.items() if k.startswith('baseline/') and k.endswith('/moving')},indent=2))
if __name__=='__main__':main()
