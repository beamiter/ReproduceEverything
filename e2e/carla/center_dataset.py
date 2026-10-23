"""Derive loader-compatible control semantics, preserving native originals."""
import argparse,csv,hashlib,json,pathlib,shutil
try:import tomllib as tomli
except ImportError:import tomli


def derive(source,output):
    source=pathlib.Path(source);output=pathlib.Path(output)
    if output.exists():raise ValueError('derived output already exists;no overwrite')
    gate=json.loads((source.parent/'analysis.json').read_text())
    if not gate['accepted']:raise ValueError('only full teacher-quality pass may be derived for training')
    metadata=tomli.loads((source/'dataset.toml').read_text());frames=list(csv.DictReader((source/'frames.csv').open()));controls=list(csv.DictReader((source/'control.csv').open()));assert len(frames)==len(controls)==metadata['samples']
    initial=[];native={}
    for ep in range(1,len(metadata['scenario_ids'])+1):
        folder=source/'telemetry'/('episode'+str(ep));ready=json.loads((folder/'ready.json').read_text());rows=list(map(json.loads,(folder/'frames.jsonl').read_text().splitlines()));byframe={f['frame']:f for f in rows};initial.append(byframe[ready['final']['frame']]['applied_before_capture'][0]);native[ep]=(folder,byframe)
    output.mkdir(parents=True);changed=0;original_hashes={};keys=list(controls[0])
    for frame,control in zip(frames,controls):
        assert all(frame[k]==control[k] for k in ('file','episode','source_frame','target_frame'))
        folder,byframe=native[int(frame['episode'])];s=byframe[int(frame['source_frame'])];t=byframe[int(frame['target_frame'])];data=(source/frame['file']).read_bytes();assert data==(folder/s['rgb_file']).read_bytes() and t['frame']==s['frame']+1 and abs(t['image_timestamp']-s['image_timestamp']-.05)<1e-6
        original_hashes[frame['file']]=hashlib.sha256(data).hexdigest();(output/frame['file']).write_bytes(data)
        for k in ('steer','throttle','brake'):
            if control['requested_'+k]!=control['raw_'+k]:changed+=1
            control['requested_'+k]=control['raw_'+k]
    shutil.copy2(source/'frames.csv',output/'frames.csv')
    with (output/'control.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(controls)
    metadata.update(episode_initial_steering=initial,derived_from=str(source.resolve()),requested_action_semantics='raw teacher proposal before envelope;executed is actual bounded RPC payload',derivation='only requested columns normalized to pre-envelope semantics;initial steering from native ready capture;RGB/raw/static/recommended/executed/frames unchanged')
    text='\n'.join(k+' = '+json.dumps(v) for k,v in metadata.items() if k!='results')+'\n'
    for r in metadata.get('results',[]):text+='\n[[results]]\n'+'\n'.join(k+' = '+json.dumps(v) for k,v in r.items())+'\n'
    (output/'dataset.toml').write_text(text)
    proof=dict(samples=len(frames),requested_cells_normalized=changed,episode_initial_steering=initial,raw_images_equal_original=True,source_frames_equal=True,training_targets_unchanged=True,actual_controls_unchanged=True,original_control_sha256=hashlib.sha256((source/'control.csv').read_bytes()).hexdigest(),derived_control_sha256=hashlib.sha256((output/'control.csv').read_bytes()).hexdigest(),rgb_sha256=original_hashes)
    (output/'derivation.json').write_text(json.dumps(proof,indent=2)+'\n');return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();r=derive(a.source,a.output);print(json.dumps({k:v for k,v in r.items() if k!='rgb_sha256'}))
