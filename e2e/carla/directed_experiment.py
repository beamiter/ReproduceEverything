#!/usr/bin/env python3
"""Six-reset directed TRAIN acquisition, then the unchanged frozen matcher once."""
import argparse,ast,copy,hashlib,json,os,pathlib,shutil,signal,subprocess,sys,time
from runtime import IMAGE
from diversity_experiment import budget_check
from scale_data import digest
REPO=pathlib.Path(__file__).resolve().parents[2]
MATCH_FUNCTIONS=('signclass','difference','profile','admissible','bipartite_bound','match')
def algorithm_ast(text,names=MATCH_FUNCTIONS):
    tree=ast.parse(text);nodes={x.name:ast.dump(x,include_attributes=False) for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names}
    if set(nodes)!=set(names):raise ValueError('missing matcher function')
    return nodes
def directed_catalog(source):
    out=copy.deepcopy(source);out['cases']=[]
    for side in ('left','right'):
        base=next(c for c in source['cases'] if c['road']==13 and c['road_kind']==side and c['id'].endswith('_center'))
        for tag,offset in zip('abc',(-.35,-.30,-.40) if side=='left' else (.35,.30,.40)):
            out['cases'].append(dict(copy.deepcopy(base),id=side+'_need_'+tag,initial_offset_m=offset,initial_yaw_deg=-2. if side=='left' else 2.))
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('client-path','road-evidence','control-evidence','diversity-evidence','support-evidence','julia','output'):p.add_argument('--'+n,required=True)
    a=p.parse_args();root=pathlib.Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error('output must be empty; no duplicate run')
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    road=pathlib.Path(a.road_evidence).resolve();control=pathlib.Path(a.control_evidence).resolve();diversity=pathlib.Path(a.diversity_evidence).resolve();support=pathlib.Path(a.support_evidence).resolve();client=str(pathlib.Path(a.client_path).resolve())
    original=support/'run-v1/contract.json';old=json.loads(original.read_text());old_source=support/'run-v1/source/e2e/carla/train_support.py'
    assert algorithm_ast(old_source.read_text())==algorithm_ast((REPO/'e2e/carla/train_support.py').read_text()),'matching algorithm changed'
    driver=road/'run-v1/model-1/policy.jls';assert digest(driver)=='d5818f9275c848b1b2be32d147965483daf1c93919e88b5a225f11355bc2b808'
    catalog=directed_catalog(json.loads((road/'run-v1/train-catalog.json').read_text()));(root/'catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
    sources=[q for folder,pattern in [(REPO/'e2e','*.jl'),(REPO/'e2e/carla','*.py')] for q in folder.glob(pattern)]+[REPO/'docs/CARLA_DIRECTED_SUPPORT.md']
    plan=dict(base_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),image=IMAGE,quality='Epic',dt=.05,cases=[{k:v for k,v in c.items() if k!='points'} for c in catalog['cases']],seeds=[321011]*3+[321012]*3,max_train_resets=6,max_actions_per_reset=100,max_labelled_source_frames=600,warmup_captures_per_reset=28,max_unique_camera_captures=768,max_new_bytes=2147483648,min_free_bytes=16106127360,min_runtime_start_free_bytes=42949672960,max_stage_seconds=1800,driver_sha256=digest(driver),driver_type='frozen original learner; current-frame teacher labels only',initialization='full actor/sensor reset and natural acceleration,no replay prefix,no state feedback to policy',inputs=['RGB','measured speed','navigation2'],formal_camera_physics='baseline unchanged,raw BGRA/RGB and3D telemetry plus measured weather recorded for warmup and action feedback',original_match_protocol=str(original),original_match_sha256=digest(original),matching_rules=old['profiles'],matching_algorithm_ast_unchanged=True,max_post_collection_matching_runs=1,mode='data comparability only; no fit or model evaluation',heldout=0,publish=False,upload=False,sources={str(q.relative_to(REPO)):digest(q) for q in sources})
    (root/'contract.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n');(root/'contract.sha256').write_text(digest(root/'contract.json')+'\n')
    for q in sources:
        dst=root/'source'/q.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(q,dst)
    stages=[];peak=0;env=dict(os.environ,JULIA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def measure(server=None):
        nonlocal peak
        files=sum(q.stat().st_size for q in root.rglob('*') if q.is_file());rw=0
        if server and (server/'container-id.txt').exists():
            cid=(server/'container-id.txt').read_text().strip();z=subprocess.run(['docker','inspect','--size',cid,'--format','{{.SizeRw}}'],text=True,capture_output=True,timeout=15)
            if z.returncode==0:rw=int(z.stdout)
        used=files+rw+(20*1024**2 if server else 0);free=shutil.disk_usage(root).free;budget_check(used,free);peak=max(peak,used)
        with (root/'budget.jsonl').open('a') as f:f.write(json.dumps(dict(utc=time.time(),file_bytes=files,container_rw_bytes=rw,log_reservation_bytes=20*1024**2 if server else 0,total_accounted_new_bytes=used,free_bytes=free))+'\n')
    def run(name,argv,live=False):
        server=root/(name+'-server') if live else None;measure()
        if live:argv=[sys.executable,'e2e/carla/runtime.py','--client-path',client,'--map','Town01','--quality','Epic','--name','juliafun-carla-directed-20261022','--output',str(server),'--']+argv
        started=time.monotonic()
        with (root/(name+'.log')).open('w') as log:
            child=subprocess.Popen(argv,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    measure(server)
                    if time.monotonic()-started>1800:raise TimeoutError('fixed stage wall budget')
                    time.sleep(2)
                code=child.returncode
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=90)
                    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
        measure();stages.append(dict(stage=name,exit=code));(root/'stages.json').write_text(json.dumps(stages,indent=2)+'\n')
        if code:raise RuntimeError(name+' failed; stop,no restart or additional collection')
        print(name+' complete',flush=True)
    try:
        run('collection',[a.julia,'--startup-file=no','--project=e2e','e2e/run_carla_directed.jl','--catalog',str(root/'catalog.json'),'--client-path',client,'--checkpoint',str(driver),'--output',str(root/'collection')],True)
        run('native-audit',[sys.executable,'e2e/carla/audit_directed.py','--collection',str(root/'collection'),'--catalog',str(root/'catalog.json'),'--output',str(root/'native-audit.json')])
        run('matching-freeze',[sys.executable,'e2e/carla/train_support.py','--action','freeze','--output',str(root/'matching'),'--teacher-data',str(control/'run-v1/teacher-data'),'--dagger-data',str(control/'run-v1/dagger-data'),'--new-data',str(diversity/'run-v1/collection/data'),'--directed-data',str(root/'collection/data'),'--reference',old['reference'],'--development',old['development'],'--fixed-protocol',str(original)])
        run('matching',[sys.executable,'e2e/carla/train_support.py','--action','audit','--output',str(root/'matching')])
        outcome=dict(status='bounded_complete',peak_accounted_new_bytes=peak,remaining_free_bytes=shutil.disk_usage(root).free,resets=6,matching_runs=1,training=0,model_evaluation=0,heldout=0,published=False,uploaded=False)
    except BaseException as exc:
        outcome=dict(status='stopped',error=type(exc).__name__+': '+str(exc),peak_accounted_new_bytes=peak,stages=stages,retried=False)
        (root/'outcome.json').write_text(json.dumps(outcome,indent=2)+'\n');raise
    (root/'outcome.json').write_text(json.dumps(outcome,indent=2)+'\n');print(json.dumps(outcome),flush=True)
if __name__=='__main__':main()
