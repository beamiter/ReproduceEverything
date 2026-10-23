#!/usr/bin/env python3
"""Freeze a finite group-gradient audit, never train/reselect or start CARLA."""
import argparse,csv,hashlib,json,pathlib,shutil,subprocess
try:import tomllib as tomli
except ImportError:import tomli
REPO=pathlib.Path(__file__).resolve().parents[2]
def digest(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def group_counts(rows):
    result={}
    for r in rows:
        value=float(r['steer_target']);name=r['side']+'_'+r['driver']+'_'+('negative' if value<-.02 else 'positive' if value>.02 else 'near_zero');result[name]=result.get(name,0)+1
    return result
def freeze(matched,root):
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise ValueError('output must be empty')
    previous=pathlib.Path(matched).resolve();paths=tomli.loads((previous/'paths.toml').read_text());inputs=[previous/'paths.toml',previous/'contract.json',previous/'gate.json']
    for key in ('old_manifest','new_manifest','development'):assert digest(paths[key])==paths[key+'_sha256'];inputs.append(pathlib.Path(paths[key]))
    plan=dict(data_plan=str(previous/'paths.toml'));inventories={}
    for arm in ('old_two','new_six'):
        directory=previous/'fits'/arm;inventories[arm]={}
        for name in ('checkpoint','exposure','batches'):
            path=directory/({'checkpoint':'diagnostic-policy.jls','exposure':'exposure.csv','batches':'batches.csv'}[name]);plan[arm+'_'+name]=str(path);inputs.append(path)
        for role in ('train','development'):
            path=directory/('final-'+role+'.csv');inputs.append(path)
            with path.open() as f:counts=group_counts(list(csv.DictReader(f)))
            assert len(counts)==8;inventories[arm][role]=counts
    plan['input_paths']=list(map(str,inputs));plan['input_sha256']=[digest(p) for p in inputs]
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in plan.items())+'\n')
    sources=[p for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in folder.glob(pattern)]+[REPO/'docs/CARLA_GRADIENT_AUDIT.md']
    contract=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),checkpoints='existing final old_two/new_six after800updates; optimizer_saved=false',manifests='unchanged frozen128/arm,usedDEV96; no selection',groups='side x teacher/learner x target sign,threshold±.02',inventories=inventories,
        gradients='each arm: full uniform+exposure total2,8TRAIN groups uniform and conditional exposure16,8DEV uniform8,numeric realTRAIN2frames1,last-batch3;30 per arm',reduction='original mean over2 outputs;steer1,drive(.2)^2=.04; conditional exact exposure within group (teacher285/286),sum group probabilities reconstructs total',sections=['all','encoder','head'],gradient_reconstruction_relative_tolerance=1e-4,numeric='two realTRAIN frames fixed firstleft_teacher_negative and firstright_learner_negative; f64 weighted .25/.75;conv1 and finalbias max AD coordinate,central epsilon1e-6,abs<=1e-7 orrel<=.005',
        counterfactual='each final checkpoint deep-copied3 times; same fresh Adam(.0003),one step each: original last64-draw batch800 composition,right-negative-learner occurrences only,remainder; repeat multiplicities retained; no DEV optimization; not historical replay',max_optimizer_steps=6,max_gradients=60,max_forward_calls=84,forward_count_definition='one each batched forward,gradient objective forward,and finite difference loss call; no kernel-invocation claim',max_wall_seconds_after_loading=180,max_new_bytes=2147483648,min_free_bytes=16106127360,outputs='group mean loss/MAE/max/sign/target range/uniqueRGB/episode/exposure,layer cosine/dot/norm,reconstruction,afterstep actual and first-order loss changes',interpretation='local opposed gradients not unique historical cause; fresh Adam counterfactual cannot reconstruct lost momentum; no policy training or deployability conclusion',collection=0,carla=0,heldout=0,new_training=0,published=False,uploaded=False,inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    (root/'contract.json').write_text(json.dumps(contract,indent=2,sort_keys=True)+'\n');(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:
        dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    print('Frozen60gradients/84forwards/6 fresh-Adam steps; no historical optimizer restoration',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--matched',required=True);p.add_argument('--output',required=True);a=p.parse_args();freeze(a.matched,pathlib.Path(a.output).resolve())
