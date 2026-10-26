#!/usr/bin/env python3
"""Preflight and run only the hash-pinned successful real-RGB CARLA baseline."""
import argparse,copy,json,os,pathlib,shutil,signal,subprocess,sys
try:import tomllib as tomli
except ImportError:import tomli
from runtime import IMAGE,check_loopback_port
from state_probe_experiment import REPO,digest,write_json,run
from weather_contract import validate_weather_contract

CONFIG=pathlib.Path(__file__).with_name('baseline_config.json')

def baseline_config():
    c=json.loads(CONFIG.read_text())
    if c['id']!='verified_town01_road13_v1':raise ValueError('unrecognized baseline configuration')
    validate_weather_contract(c['weather_contract']);return c

def trusted_checkpoint(path,c):
    if not path.is_file():raise FileNotFoundError('trusted local12/12checkpoint missing: '+str(path)+' expectedSHA256 '+c['checkpoint_sha256'])
    if digest(path)!=c['checkpoint_sha256']:raise ValueError('checkpoint hash mismatch; failed/unknown candidates are not default policy')

def find_julia(explicit=None):
    requested=explicit or os.environ.get('JULIA')
    if requested:
        selected=shutil.which(requested) or requested
        if pathlib.Path(selected).is_file() and os.access(selected,os.X_OK):return str(pathlib.Path(selected).resolve())
        raise FileNotFoundError('requested existing Julia executable missing: '+requested)
    candidates=[str(pathlib.Path.home()/'.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia'),shutil.which('julia')]
    for p in candidates:
        if p and pathlib.Path(p).is_file() and os.access(p,os.X_OK):return str(pathlib.Path(p).resolve())
    raise FileNotFoundError('Julia1.12.6 required; no automatic install')

def command(argv,timeout=30):
    p=subprocess.run(argv,text=True,capture_output=True,timeout=timeout)
    if p.returncode:raise RuntimeError(' '.join(argv[:3])+' failed: '+(p.stderr or p.stdout).strip()[:1000])
    return p.stdout.strip()

def preflight(base,checkpoint,client,julia):
    c=baseline_config();trusted_checkpoint(checkpoint,c)
    if sys.version_info[:2]!=(3,10):raise ValueError('existing CARLA wheel expects Python3.10')
    manifest=REPO/'e2e/Manifest-v1.12.toml';m=tomli.loads(manifest.read_text())
    if m['julia_version']!='1.12.6' or m['deps']['Flux'][0]['version']!='0.16.10':raise ValueError('baseline pinned environment mismatch')
    if not client.is_dir():raise FileNotFoundError('existing task-local CARLA0.9.16 wheel required: '+str(client))
    script="import sys,json;sys.path.insert(0,sys.argv[1]);import carla,numpy; c=carla.Client('127.0.0.1',25200);print(json.dumps(dict(version=c.get_client_version(),file=carla.__file__,numpy=numpy.__version__)))"
    wheel=json.loads(command([sys.executable,'-c',script,str(client)]))
    if wheel['version']!='0.9.16' or not pathlib.Path(wheel['file']).resolve().is_relative_to(client.resolve()):raise ValueError('CARLA wheel version or location mismatch')
    version=tuple(int(__import__('re').match(r'\d+',p).group()) for p in wheel['numpy'].split('.')[:3])
    if not (1,21,5)<=version<(3,0,0):raise ValueError('camera dependencies require numpy>=1.21.5,<3')
    for port in (25200,25201):check_loopback_port(port)
    image=command(['docker','image','inspect',IMAGE,'--format','{{.Id}}'])
    if image!='sha256:'+IMAGE.split('@sha256:')[1]:raise ValueError('CARLA image digest mismatch')
    runtime_info=command(['docker','info','--format','{{json .Runtimes}}\n{{.DockerRootDir}}']).splitlines();runtimes=json.loads(runtime_info[0]);docker_root=runtime_info[1]
    if 'nvidia' not in runtimes:raise ValueError('NVIDIA Docker runtime required')
    taskfree=shutil.disk_usage(base).free;dockerfree=shutil.disk_usage(docker_root).free
    if min(taskfree,dockerfree)<40*1024**3:raise RuntimeError('40GiB startup disk margin required; no deletion/prune')
    gpu=command(['nvidia-smi','--id=0','--query-gpu=name,memory.free,memory.total','--format=csv,noheader,nounits']);parts=[x.strip() for x in gpu.split(',')]
    if int(parts[1])<8192:raise RuntimeError('less than8GiB GPU0 memory available; no process takeover')
    env=dict(os.environ,JULIA_DEPOT_PATH=os.environ.get('JULIA_DEPOT_PATH','/tmp/juliafun-depot:'+str(pathlib.Path.home()/'.julia')),JULIA_PKG_OFFLINE='true',JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    p=subprocess.run([julia,'--startup-file=no','--project='+str(REPO/'e2e'),str(REPO/'e2e/check_carla_baseline.jl'),'--checkpoint',str(checkpoint),'--sha',c['checkpoint_sha256'],'--parameter-sha',c['parameter_sha256']],cwd=REPO,env=env,text=True,capture_output=True,timeout=120)
    if p.returncode:raise RuntimeError('offline Julia/model preflight failed: '+p.stderr[-1500:])
    model=tomli.loads(p.stdout)
    return dict(status='ready',model=model,client=wheel,julia=julia,manifest_sha256=digest(manifest),image=IMAGE,image_id=image,GPU0=gpu,free_task_bytes=taskfree,free_docker_bytes=dockerfree,ports=[25200,25201],video_tools={n:shutil.which(n) for n in ('ffmpeg','ffprobe')},docker_runtime='nvidia',training=0,model_driving=False)

def freeze(root,profile,checkpoint,client,julia,pre):
    c=baseline_config();episodes=c['profiles'][profile];cases=[];wanted={e['case'] for e in episodes}
    for original in c['cases']:
        if original['id'] in wanted:
            case={k:copy.deepcopy(v) for k,v in original.items() if k!='source_role'};case['points']=c['routes'][case['side']];cases.append(case)
    catalog=dict(format=1,map='Town01',purpose='verified_baseline',baseline_max_resets=len(episodes),cases=cases,teacher=c['teacher'],teacher_gain=c['teacher_gain'],evaluation=c['evaluation'],control_transport='batch',weather_contract=c['weather_contract'])
    write_json(root/'catalog.json',catalog);protocol=dict(profile=profile,episodes=episodes,logical_split='historical original-condition compatibility regression; usedDEV demo;not newheldout or generalization',weather_contract=c['weather_contract'],model_sha256=c['checkpoint_sha256'],parameter_sha256=c['parameter_sha256'],max_resets=len(episodes),max_preparation_ticks=32,max_main_steps=200,acceptance='all registered normal goals,zero collision/lane/timeout;no thresholds/weights/initconditions changed;no retry or fallback',source_success='12/12normal on seenroad13 with72visual/simple trials at3abd0f4;not reproduction of full72here',inputs=['actual64x40RGB','measuredspeed','navigation2'],GT='setup/teacher preparation/evaluation only;no teacher main controls or inference shortcut',training=0,heldout=0,pushed=False,uploaded=False)
    write_json(root/'protocol.json',protocol);inputs=[CONFIG,checkpoint,root/'catalog.json',root/'protocol.json',REPO/'e2e/Manifest-v1.12.toml'];paths=dict(map='Town01',catalog=str(root/'catalog.json'),checkpoint=str(checkpoint),sidecar_path=str(REPO/'e2e/carla/baseline_sidecar.py'),case_ids=[e['case'] for e in episodes],seeds=[e['seed'] for e in episodes],modes=['normal']*len(episodes),sides=[e['side'] for e in episodes],conditions=[e['condition'] for e in episodes],input_paths=list(map(str,inputs)),input_sha256=list(map(digest,inputs)))
    (root/'paths.toml').write_text('\n'.join(k+' = '+json.dumps(v) for k,v in paths.items())+'\n')
    sources=[p for d,pat in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for p in d.glob(pat)]+[REPO/'docs/CARLA_BASELINE_DELIVERY.md'];plan=dict(base_sha=command(['git','-C',str(REPO),'rev-parse','HEAD']),profile=profile,episodes=episodes,evaluation=c['evaluation'],evaluation_kind='screen',logical_split=protocol['logical_split'],max_resets=len(episodes),max_source_observations=len(episodes)*200,max_online_model_forwards=len(episodes)*200,max_camera_captures=len(episodes)*260,max_native_wall_seconds=1800,max_offline_stage_seconds=600,max_new_bytes=536870912,max_stage_new_bytes=536870912,min_free_bytes=16106127360,prior_accounted_bytes=0,client=str(client),julia=julia,container='juliafun-carla-baseline-'+profile+'-'+__import__('hashlib').sha256(str(root).encode()).hexdigest()[:8],map='Town01',image=IMAGE,quality='Epic',ports=[25200,25201],training=0,heldout=0,published=False,uploaded=False,limitations=c['limits'],inputs={str(p):digest(p) for p in inputs+[root/'paths.toml']},sources={str(p.relative_to(REPO)):digest(p) for p in sources})
    write_json(root/'contract.json',plan);(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for p in sources:dst=root/'source'/p.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)

def assess(root):
    c=baseline_config();p=json.loads((root/'contract.json').read_text());a=json.loads((root/'native-analysis.json').read_text());replay=tomli.loads((root/'replay/proof.toml').read_text());catalog=json.loads((root/'catalog.json').read_text())
    counts=(p['max_resets'],a['counts']['resets'],a['counts']['ready'],a['main_teacher_actions'],a['heldout'])
    if any(type(value) is not int or value<0 for value in counts):
        raise ValueError('baseline evidence counts must be nonnegative integers')
    if type(a['accepted']) is not bool or type(a['all_native_checks_passed']) is not bool:
        raise ValueError('baseline evidence flags must be booleans')
    if not (a['counts']['resets']==p['max_resets'] and a['counts']['ready']<=p['max_resets'] and a['main_teacher_actions']==0 and a['heldout']==0 and a['all_native_checks_passed']):
        raise ValueError('baseline native evidence violates the frozen evaluation contract')
    from weather_pair_sidecar import weather_readback_difference
    delta=0.
    for f in (root/'collection/telemetry').glob('episode*/frames.jsonl'):
        for r in map(json.loads,f.read_text().splitlines()):delta=max(delta,weather_readback_difference(r['weather'],c['weather_contract']))
    model=pathlib.Path(tomli.loads((root/'paths.toml').read_text())['checkpoint']);trusted_checkpoint(model,c)
    result=dict(status='compatibility_passed' if a['accepted'] else 'compatibility_failed',accepted=a['accepted'],profile=p['profile'],source_model_sha256=c['checkpoint_sha256'],counts=a['counts'],summary=a['summary'],episodes=a['episodes'],weather_readback_max_delta=delta,replay=replay,cleanup=a['cleanup'],heldout=0,training=0,pushed=False,uploaded=False,limits=c['limits'])
    write_json(root/'baseline-result.json',result);print(json.dumps({k:result[k] for k in ('status','profile','counts','summary')}));return result['accepted']

def local_demo_videos(root):
    from export_ready_videos import export
    export(root,root/'local-videos')
    if sum(p.stat().st_size for p in root.rglob('*') if p.is_file())>536870912 or shutil.disk_usage(root).free<16106127360:raise RuntimeError('postprocessing disk budget')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',choices=['preflight','demo','regression','evaluate'],default='demo');p.add_argument('--output',required=True);p.add_argument('--base',default=str(REPO.parent));p.add_argument('--checkpoint');p.add_argument('--client-path');p.add_argument('--julia');a=p.parse_args();base=pathlib.Path(a.base).resolve();root=pathlib.Path(a.output).resolve()
    if root.exists():raise FileExistsError('new output required; inspect prior outcome rather than repeating')
    root.mkdir(parents=True);cfg=baseline_config();checkpoint=pathlib.Path(a.checkpoint).resolve() if a.checkpoint else base/cfg['checkpoint_relative'];client=pathlib.Path(a.client_path).resolve() if a.client_path else base/'carla-client'
    try:
        julia=find_julia(a.julia);pre=preflight(base,checkpoint,client,julia);write_json(root/'preflight.json',pre)
        if a.action=='preflight':print(json.dumps(pre));return 0
        if a.action=='demo' and not all(pre['video_tools'].values()):raise RuntimeError('demo requires existing ffmpeg/ffprobe; no automatic install')
        freeze(root,a.action,checkpoint,client,julia,pre);run(root,policy=True,budget_root=root);passed=assess(root)
        if a.action=='demo':local_demo_videos(root)
        return 0 if passed else 1
    except BaseException as e:
        write_json(root/'launcher-error.json',dict(action=a.action,target=str(root),error=type(e).__name__+': '+str(e),repeated=False,training=0));raise

if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()));raise SystemExit(main())
