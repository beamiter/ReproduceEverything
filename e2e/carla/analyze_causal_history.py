"""One frozen per-side DEV gate; no optimization or online success inference."""
import argparse,json,pathlib
try:import tomllib as tomli
except ImportError:import tomli
from state_probe_experiment import write_json,digest


def gate(control,history):
    rows=[]
    for side in ('left','right'):
        a=control['parts'][side];b=history['parts'][side]
        checks=dict(relative_steer=a['steer_mae']>0 and b['steer_mae']<=.85*a['steer_mae'],absolute_steer=b['steer_mae']<=.04,
            maximum_steer=b['steer_max']<=.15,drive_nonregression=b['drive_mae']<=a['drive_mae']+.02,
            obvious_wrong_nonregression=b['obvious_wrong_sign']<=a['obvious_wrong_sign'])
        rows.append(dict(side=side,control=a,history=b,checks=checks,passed=all(checks.values())))
    return all(r['passed'] for r in rows),rows


def analyze(root):
    out=root/'offline-analysis.json'
    if out.exists():raise ValueError('one decision only; preserve all failed results')
    fits=root/'fits';summary=tomli.loads((fits/'summary.toml').read_text());results={r['arm']:r for r in summary['results']};assert summary['same_order_and_exposure'] and not summary['development_optimized'] and summary['paired_updates']<=800
    assert results['repeated_current']['initial_parameter_sha256']==results['real_past']['initial_parameter_sha256']
    assert all(r['parameter_count']==37826 and r['checkpoint_roundtrip_exact'] and r['train_inference_equal'] and r['cnn_parameter_change']>0 and all(x>0 for x in r['first_encoder_slot_gradient_norms']) for r in results.values())
    accepted,parts=gate(results['repeated_current']['final']['development'],results['real_past']['final']['development'])
    report=dict(status='offline_gate_passed_live_not_yet_assessed' if accepted else 'offline_gate_failed_no_new_live_run',accepted=accepted,parts=parts,
        updates_each=summary['paired_updates'],exposure_each=results['real_past']['current_sample_exposure'],RGB_slot_exposure_each=results['real_past']['RGB_slot_exposure'],
        shared_optimization_seconds=summary['shared_optimization_seconds'],stop_reason=summary['stop_reason'],results=results,
        model_sha256={a:digest(fits/a/'diagnostic-policy.jls') for a in results},heldout=0,new_live_resets=0,
        limits='40previously usedDEV currentframes,4episodes;trainingfit andofflineDEVloss not driving;conditional live phase onlyallowed by all preregistered gates; finitefailure not incapacityproof')
    write_json(out,report);print(json.dumps({k:report[k] for k in ('status','accepted','parts','updates_each','exposure_each','shared_optimization_seconds','stop_reason')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();analyze(pathlib.Path(a.run).resolve())
