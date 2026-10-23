#!/usr/bin/env python3
"""Run every current module suite and all CARLA contracts offline, no simulator."""
import argparse,json,os,pathlib,signal,subprocess,time,shutil
ROOT=pathlib.Path(__file__).resolve().parents[1]

def commands(julia):
    wrap=str(ROOT/'scripts/test_entry.jl')
    entries=[('core','core','core/test/runtests.jl'),('astar','astar','astar/astar_final_test.jl'),('embedding','embedding','embedding/embedding_final_test.jl'),('diffusion','diffusion','diffusion/diffusion_final_test.jl'),('traj','traj','traj/traj_final_test.jl'),('rl','rl','rl/rl_final_test.jl'),('dl','dl','dl/transformer_final_test.jl'),('exp','exp','exp/exp_final_test.jl'),('bicycle','bicycle','bicycle/bicycle_final_test.jl'),('full_e2e','e2e','e2e/full_tests.jl')]
    rows=[(name,[julia,'--startup-file=no']+(['--compiled-modules=existing'] if name=='bicycle' else [])+['--project='+str(ROOT/project),wrap,str(ROOT/script)]) for name,project,script in entries]
    rows += [('python',[os.sys.executable,'-m','unittest','discover','-s','e2e/carla','-p','test_*.py']),('core_example',[julia,'--startup-file=no','--project=core','examples/core_demo.jl']),('inventory',[julia,'--startup-file=no','--project=core','scripts/notebook_inventory.jl','--check'])]
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--julia',required=True);p.add_argument('--output',required=True);p.add_argument('--only',help='explicit comma-separated affected-suite rerun; default runs full matrix');a=p.parse_args();out=pathlib.Path(a.output).resolve()
    if out.exists():raise FileExistsError('new output required; preserve previous failures')
    out.mkdir(parents=True);env=dict(os.environ,JULIA_DEPOT_PATH=os.environ.get('JULIA_DEPOT_PATH','/tmp/juliafun-depot:'+str(pathlib.Path.home()/'.julia')),JULIA_PKG_OFFLINE='true',JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GKSwstype='100');results=[]
    all_commands=commands(a.julia);selected=all_commands
    if a.only:
        wanted=set(a.only.split(','));known={n for n,_ in all_commands}
        if not wanted<=known:raise ValueError('unknown suite selection')
        selected=[x for x in all_commands if x[0] in wanted]
    for name,cmd in selected:
        print('starting '+name,flush=True);start=time.monotonic();code=None;error=None
        suite_env=env
        if name=='bicycle' and pathlib.Path('/tmp/juliafun-bicycle-depot').is_dir():suite_env=dict(env,JULIA_DEPOT_PATH='/tmp/juliafun-bicycle-depot:'+env['JULIA_DEPOT_PATH'])
        with (out/(name+'.log')).open('w') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=suite_env,stdout=log,stderr=subprocess.STDOUT)
            try:code=child.wait(timeout=900)
            except subprocess.TimeoutExpired:error='900second per-suite limit'
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=15)
                    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
        results.append(dict(suite=name,command=cmd,exit=code,error=error,seconds=time.monotonic()-start,log=str(out/(name+'.log'))))
        (out/'summary.json').write_text(json.dumps(dict(results=results,complete=len(results)==len(selected),full_run=len(selected)==len(all_commands),simulation=0,excluded={'examples/bicycle_demo.jl':'interactive plotting application,not a headless automated test; numerical bicycle suite included'}),indent=2)+'\n');print(name,'exit',code,'seconds',round(results[-1]['seconds'],2),flush=True)
    return int(any(r['exit']!=0 for r in results))
if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()));raise SystemExit(main())
