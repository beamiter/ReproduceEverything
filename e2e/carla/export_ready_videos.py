#!/usr/bin/env python3
"""Export ALL normal episodes from audited native evidence; local files only."""
import argparse,csv,hashlib,json,pathlib,subprocess
try:import tomllib as tomli
except ImportError:import tomli


def sequence(folder,trace):
    ready=json.loads((folder/'ready.json').read_text());native={r['frame']:r for r in map(json.loads,(folder/'frames.jsonl').read_text().splitlines())}
    ids=[ready['final']['frame']]
    for r in trace:
        if int(r['source_frame'])!=ids[-1] or int(r['target_frame'])!=ids[-1]+1:raise ValueError('broken actual feedback sequence')
        ids.append(int(r['target_frame']))
    return [native[i] for i in ids]


def export(root,output):
    report=json.loads((root/'native-analysis.json').read_text());meta=tomli.loads((root/'collection/summary.toml').read_text());rows=list(csv.DictReader((root/'collection/trace.csv').open()))
    if not report['all_native_checks_passed']:raise ValueError('audited native evidence required')
    if output.exists():raise ValueError('new local output directory required')
    output.mkdir(parents=True);videos=[]
    for e in meta['results']:
        if e['mode']!='normal':continue
        ep=e['episode'];folder=root/'collection/telemetry'/f'episode{ep}';trace=[r for r in rows if int(r['episode'])==ep];frames=sequence(folder,trace)
        file=output/f"normal-{e['side']}-{e['condition']}-seed{e['seed']}.mp4";command=['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','64x40','-r','20','-i','pipe:0','-vf','scale=640:400:flags=neighbor','-c:v','libx264','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(file)]
        child=subprocess.Popen(command,stdin=subprocess.PIPE);hashes=[]
        try:
            for r in frames:
                rgb=(folder/r['rgb_file']).read_bytes();h=hashlib.sha256(rgb).hexdigest()
                if len(rgb)!=7680 or h!=r['decoded_rgb_sha256']:raise ValueError('native RGB changed')
                child.stdin.write(rgb);hashes.append(h)
            child.stdin.close();code=child.wait(timeout=60)
            if code:raise RuntimeError('local video encode failed')
        finally:
            if child.poll() is None:child.terminate();child.wait(timeout=10)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=codec_name,width,height,nb_read_frames:format=duration','-of','json',str(file)],text=True));assert int(probe['streams'][0]['nb_read_frames'])==len(frames)
        videos.append(dict(file=str(file),bytes=file.stat().st_size,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),case=e['case'],seed=e['seed'],success=e['success'],terminal=e['terminal'],source_frame_count=len(frames),native_rgb_sequence_sha256=hashlib.sha256('\n'.join(hashes).encode()).hexdigest(),probe=probe))
    manifest=dict(local_only=True,uploaded=False,all_normal_episodes_included=True,source=str(root),contents='actual ready RGB followed by every control-feedback frame;not replayed controls or an independent new run',native_resolution=[64,40],display_resolution=[640,400],upscaling='nearest-neighbor for viewing,adds no sensor detail',simulated_fps=20,actual_wall_realtime_claim=False,videos=videos)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(dict(exported=len(videos),bytes=sum(v['bytes'] for v in videos),local_only=True)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();export(pathlib.Path(a.run).resolve(),pathlib.Path(a.output).resolve())
