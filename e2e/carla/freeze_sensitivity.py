#!/usr/bin/env python3
"""Freeze previously used development frames; never reclassify them as test/train."""
import argparse, csv, json, pathlib, subprocess
from sensitivity_data import digest, selected_samples, REGIONS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('camera-run','reference','catalog','checkpoint','output'): p.add_argument('--'+key,required=True)
    a=p.parse_args(); root=pathlib.Path(a.output).resolve()
    if root.exists() and any(root.iterdir()): p.error('output must be empty')
    catalog_path=pathlib.Path(a.catalog).resolve(); catalog=json.loads(catalog_path.read_text())
    assert catalog['teacher']=='rear_axle_pursuit' and catalog['map']=='Town01'
    samples, inputs=selected_samples(pathlib.Path(a.camera_run).resolve(), pathlib.Path(a.reference).resolve(),catalog)
    model=pathlib.Path(a.checkpoint).resolve()
    assert digest(model)=='a85c01bb946b36534ab976aa99337840e41a2612d45e920485bba313eb8dfe94'
    root.mkdir(parents=True,exist_ok=True)
    with (root/'samples.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)
    inputs[str(catalog_path)]=digest(catalog_path);inputs[str(model)]=digest(model)
    repo=pathlib.Path(__file__).resolve().parents[2]
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),source_classification='already-used development diagnostic; not training or independent test',
        samples=960,baseline_samples=240,profiles=['baseline','cloudless','no_postprocess','cloudless_no_postprocess'],cases=['left_center','right_center'],repetitions=3,
        steps=40,time_bins='1-10,11-20,21-30,31-40; moving separately speed>.5m/s',regions=REGIONS,sign_deadband=.02,
        fixed_input_passes=2,directed_pairs=1920,regional_replacements=5760,baseline_black_occlusions=960,total_model_calls=8640,
        primary='baseline only; other pre-existing camera profiles separate descriptive strata',
        teacher='existing rear-axle teacher reconstructed from saved truth; agrees with old current-state labels,never a network input',
        intervention='replace exactly one row band using same-state/profile other repeat; each direction; full donor is positive control; regions are not semantic masks or unique causal explanations',
        occlusion='black one band or entire image on baseline samples only; synthetic counterfactual,not physical observation',
        analysis='steer/drive distribution,teacher desired/recommended error,time/side,pixel-action association,deadband sign changes,maximum cases; dependent frames/pairs not independent trials',
        candidate_gate='no automatic training; consider a single candidate only if paired evidence supplies a directionally consistent mechanism in both moving left/right cases; noise reduction alone or offline MAE gain is insufficient for a driving claim',
        fits=0,native_runs=0,heldout=0,publish=False,upload=False,samples_sha256=digest(root/'samples.csv'),inputs=inputs,
        sources={str(f.relative_to(repo)):digest(f) for f in [repo/'e2e/carla/sensitivity_data.py',repo/'e2e/carla/freeze_sensitivity.py',repo/'e2e/run_carla_sensitivity.jl',repo/'e2e/carla/analyze_sensitivity.py']})
    (root/'contract.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n');(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    print('Frozen960 previously-used diagnostic frames; no training/independent test/native run')
if __name__=='__main__': main()
