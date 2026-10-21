#!/usr/bin/env python3
import argparse,json,pathlib,sys
from route_scenarios import catalog
p=argparse.ArgumentParser();p.add_argument('--client-path',required=True);p.add_argument('--port',type=int,default=25200);p.add_argument('--output',required=True)
p.add_argument('--exclude-catalog')
a=p.parse_args();sys.path.insert(0,str(pathlib.Path(a.client_path).resolve()))
import carla
c=carla.Client('127.0.0.1',a.port);c.set_timeout(20)
world=c.get_world();excluded=[]
if a.exclude_catalog:
    other=json.loads(pathlib.Path(a.exclude_catalog).read_text())
    if other['map']!=world.get_map().name.split('/')[-1]:raise ValueError('road exclusion map mismatch')
    excluded=sorted({p['road'] for case in other['cases'] for p in case['points']})
r=catalog(world,carla,excluded);r['available_maps']=c.get_available_maps()
pathlib.Path(a.output).write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps({'map':r['map'],'cases':[(x['id'],len(x['points']),x['goal_s']) for x in r['cases']],'available_maps':r['available_maps']}),flush=True)
