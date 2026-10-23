"""One bounded offline fit, fixed gate and recorded-native pipeline replay."""
import argparse,json,os,pathlib,signal,shutil,subprocess,sys,time
from state_probe_experiment import REPO,digest,write_json


def run(root):
    if (root/'fits').exists():raise ValueError('fit exists; no repeat training')
    contract=json.loads((root/'contract-source-v2.json').read_text())
    for p,h in contract['inputs'].items():assert digest(p)==h,p
    for p,h in contract['sources'].items():assert digest(REPO/p)==h,p
    env=dict(os.environ,JULIA_DEPOT_PATH='/tmp/juliafun-depot:/home/ubuntu/.julia',JULIA_PKG_OFFLINE='true',JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');julia='/home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia';peak=0
    def measure():
        nonlocal peak
        files=sum(p.stat().st_size for p in root.parent.rglob('*') if p.is_file());free=shutil.disk_usage(root).free;peak=max(peak,files)
        with (root.parent/'budget.jsonl').open('a') as f:f.write(json.dumps(dict(utc=time.time(),bytes=files,free_bytes=free))+'\n')
        if files>2*1024**3 or free<15*1024**3:raise RuntimeError('disk budget')
    def stage(name,cmd,timeout):
        start=time.monotonic()
        with (root.parent/(name+'.log')).open('w') as log:
            child=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    measure()
                    if time.monotonic()-start>timeout:raise TimeoutError('stage wall limit')
                    time.sleep(2)
                if child.returncode:raise RuntimeError(name+' failed; no implicit retry')
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=15)
                    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
        print(name+' complete',flush=True)
    try:
        measure();stage('fit',[julia,'--startup-file=no','--project=e2e','e2e/run_carla_causal_fit.jl','--plan',str(root/'paths.toml'),'--output',str(root/'fits')],360)
        stage('offline-gate',[sys.executable,'e2e/carla/analyze_causal_history.py','--run',str(root)],60)
        stage('pipeline-replay',[julia,'--startup-file=no','--project=e2e','e2e/check_carla_causal_history.jl','--root',str(root),'--mode','replay'],180)
        a=json.loads((root/'offline-analysis.json').read_text());result=dict(status='offline_gate_passed_requires_frozen_live_execution' if a['accepted'] else 'offline_complete_gate_failed_no_live',accepted=a['accepted'],peak_bytes=peak,free_bytes=shutil.disk_usage(root).free,new_live_resets=0,heldout=0,pushed=False,uploaded=False)
    except BaseException as e:
        result=dict(status='stopped',error=type(e).__name__+': '+str(e),peak_bytes=peak,retried=False);write_json(root/'outcome.json',result);raise
    write_json(root/'outcome.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()));run(pathlib.Path(a.run).resolve())
