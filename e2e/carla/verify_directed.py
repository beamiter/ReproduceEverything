"""Verify saved FULL directed manifests without rerunning matching or simulation."""
import argparse,collections,csv,hashlib,json,pathlib
from train_support import difference,signclass

def rows(path):
    with pathlib.Path(path).open() as stream:return list(csv.DictReader(stream))
def digest(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def check_pairs(anchors,selected,limits):
    assert len(anchors)==len(selected)==8
    assert len({r['episode'] for r in selected})>=3,'FULL solution requires three resets per side'
    assert len({r['tensor_sha256'] for r in selected})==8
    report=[]
    for a,b in zip(anchors,selected):
        assert all(a[k]==b[k] for k in ('side','road','lane','role','driver','command'))
        assert a['role']=='train' and a['driver']=='learner'
        assert b['collection_dataset']=='directed_learner' and b['episode'].startswith('learnerdirected:')
        assert float(a['speed'])>.5 and float(b['speed'])>.5
        assert signclass(a['desired_steer'])==signclass(b['desired_steer'])
        deltas={k:difference(a,b,k) for k in limits}
        assert all(deltas[k]<=v for k,v in limits.items())
        report.append(dict(anchor_uid=a['uid'],candidate_uid=b['uid'],candidate_episode=b['episode'],differences=deltas))
    gaps=[abs(int(a['source_frame'])-int(b['source_frame'])) for i,a in enumerate(selected) for b in selected[i+1:] if a['episode']==b['episode']]
    assert not gaps or min(gaps)>=3
    return dict(pairs=report,episodes=sorted({r['episode'] for r in selected}),minimum_frame_gap=min(gaps) if gaps else None,max_differences={k:max(p['differences'][k] for p in report) for k in limits},target_signs=dict(collections.Counter(signclass(r['desired_steer']) for r in selected)))

def verify(run,support):
    root=pathlib.Path(run);old=pathlib.Path(support);matching=root/'matching'
    plan=json.loads((matching/'contract.json').read_text());result=json.loads((matching/'result.json').read_text())
    original=json.loads((old/'contract.json').read_text());inherited=plan['original_frozen_protocol']
    assert inherited['sha256']==digest(old/'contract.json') and inherited['unchanged']
    assert all(plan[k]==original[k] for k in inherited['rules_checked'])
    assert digest(plan['reference'])==original['input_hashes'][original['reference']]
    assert digest(plan['development'])==original['input_hashes'][original['development']]
    inputs=json.loads((matching/'inputs-verified.json').read_text())
    for path,expected in inputs.items():assert digest(path)==expected,path
    old_rows=rows(old/'train-inventory.csv');inventory=rows(matching/'train-inventory.csv');byuid={r['uid']:r for r in inventory}
    native=json.loads((root/'native-audit.json').read_text());added=native['labelled_frames']
    assert native['all_native_proofs_passed'] and 0<added<=600
    assert len(old_rows)==1730 and len(inventory)==1730+added and len(byuid)==len(inventory)
    for r in old_rows:assert all(byuid[r['uid']][k]==v for k,v in r.items()),r['uid']
    new_rows=[r for r in inventory if r['collection_dataset']=='directed_learner']
    assert len(new_rows)==added and len({r['episode'] for r in new_rows})==6
    assert result['leakage']==dict(episode=0,rgb=0,policy_input=0)
    for key in ('tensor_sha256','policy_input_hash'):assert len({r[key] for r in inventory})==len(inventory)
    # Verify selected rows against the saved FULL assignments, not maximum_partial.
    profiles={}
    for tier,limits in plan['profiles'].items():
        assert result['profiles'][tier]['full_manifest_ready']
        hashes=json.loads((matching/tier/'manifest-hashes.json').read_text())
        for name,expected in hashes.items():assert digest(matching/tier/name)==expected
        a=rows(matching/tier/'old128.csv');b=rows(matching/tier/'new128.csv')
        for arm in (a,b):
            assert len(arm)==128 and all(r['role']=='train' and r==byuid[r['uid']] for r in arm)
            for key in ('uid','tensor_sha256','policy_input_hash'):assert len({r[key] for r in arm})==128
        ta=[r for r in a if r['driver']=='teacher'];tb=[r for r in b if r['driver']=='teacher']
        assert len(ta)==112 and ta==tb
        details={}
        for side in ('left','right'):
            anchors=[r for r in a if r['driver']=='learner' and r['side']==side]
            selected=[r for r in b if r['driver']=='learner' and r['side']==side]
            goal=result['profiles'][tier][side]['full_goal'];assert goal['status']=='feasible' and goal['matched']==8
            pool=sorted([r for r in inventory if r['side']==side and r['source_family']=='new_learner' and float(r['speed'])>.5],key=lambda r:r['uid'])
            expected=[pool[p['candidate']] for p in goal['pairs']]
            assert [p['anchor'] for p in goal['pairs']]==list(range(8)) and selected==expected
            details[side]=check_pairs(anchors,selected,limits)
        recovery_a=[r for r in a if r['driver']=='learner'];recovery_b=[r for r in b if r['driver']=='learner']
        overlap={k:len({r[k] for r in recovery_a}&{r[k] for r in recovery_b}) for k in ('uid','tensor_sha256','policy_input_hash')}
        assert not any(overlap.values())
        profiles[tier]=dict(manifest_sha256=hashes,common_teacher=112,old_recovery=16,new_recovery=16,recovery_overlap=overlap,old_episode_count=len({r['episode'] for r in a}),new_episode_count=len({r['episode'] for r in b}),sides=details)
    return dict(full_manifests_verified=True,profiles=profiles,unchanged_old_train_rows=1730,appended_real_train_rows=added,inventory_unique_images=len(inventory),train_development_leakage=result['leakage'],matching_rerun=False,training=0,heldout=0,downstream_source_order=plan['paths'],caveat='old actual weather/full3D absent; expected-weather matching is not pixel or full physical equivalence; shared teacher112 intentionally overlap between arms')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','support','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();out=pathlib.Path(a.output)
    if out.exists():p.error('output exists; do not overwrite a prior certificate')
    out.write_text(json.dumps(verify(a.run,a.support),indent=2)+'\n')
