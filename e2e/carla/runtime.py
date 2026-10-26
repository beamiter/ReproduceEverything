#!/usr/bin/env python3
"""Start only a task-owned, loopback-only CARLA container; always clean it up.

Requires the pinned official image to have been pulled explicitly beforehand.
The optional command after -- runs while the dedicated server is alive.
"""
import argparse
import json
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

IMAGE = 'carlasim/carla@sha256:aaf1df22702780ece072069e23d03c4879b002ae028c79744b09c4c7ddbae953'


def checked(argv):
    result = subprocess.run(argv,text=True,capture_output=True,timeout=30)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} failed: {result.stderr.strip()[:600]}")
    return result.stdout.strip()


def docker_data_root():
    """Read the active daemon's data directory, including custom installations."""
    root = json.loads(checked(['docker', 'info', '--format', '{{json .DockerRootDir}}']))
    if not isinstance(root, str) or not root or not pathlib.Path(root).is_absolute():
        raise ValueError('Docker data root must be an absolute directory')
    return root


def container_command(name, port, token, quality="Low"):
    if quality not in ("Low","Epic"):raise ValueError("unsupported rendering quality")
    return ['docker','run','-d','--init','--name',name,'--pull=never',
            '--label','org.juliafun.task=carla-runtime-20261021',
            '--label',f'org.juliafun.run={token}',
            '--runtime=nvidia','--gpus','device=0','--cpus=8','--memory=24g','--shm-size=2g',
            '--log-opt','max-size=10m','--log-opt','max-file=2',
            '-e','NVIDIA_DRIVER_CAPABILITIES=graphics,compute,utility','-e','OMP_NUM_THREADS=8',
            '-p',f'127.0.0.1:{port}:{port}','-p',f'127.0.0.1:{port+1}:{port+1}',
            IMAGE,'bash','CarlaUE4.sh','-RenderOffScreen','-nosound',f'-quality-level={quality}',
            f'-carla-rpc-port={port}','-ResX=320','-ResY=200','-stdout','-FullStdOutLogOutput','-unattended']


def check_loopback_port(port):
    with socket.socket() as probe:
        # Permit recently closed connections in TIME_WAIT, never a listener.
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        probe.bind(('127.0.0.1',port))


def run_owned_command(command, termination_timeout=15, **popen_kwargs):
    """Do not leave a client child running when the launcher is interrupted."""
    child = subprocess.Popen(command, **popen_kwargs)
    try:
        return child.wait()
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=termination_timeout)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)


class OwnedCarlaServer:
    def __init__(self, name, port, output, quality="Low"):
        if quality not in ("Low","Epic"):raise ValueError("unsupported rendering quality")
        self.quality=quality
        if not name.startswith('juliafun-carla-'):
            raise ValueError('container name must be task-scoped')
        if not 1024 <= port <= 65534:
            raise ValueError('use an unprivileged RPC port with room for its stream port')
        self.name,self.port,self.output=name,port,pathlib.Path(output)
        self.cid=None
        self.token=uuid.uuid4().hex
        self.output.mkdir(parents=True,exist_ok=True)

    def recover_owned_id(self):
        """Read back only this invocation's label after uncertain CLI output."""
        ids=checked(['docker','ps','-aq','--no-trunc','--filter',f'label=org.juliafun.run={self.token}']).splitlines()
        if len(ids)>1 or any(re.fullmatch('[a-f0-9]{64}',x) is None for x in ids):
            raise RuntimeError('unexpected owned-container lookup result')
        if ids:self.cid=ids[0]

    def start(self, carla, map_name='Town01', timeout=180):
        if shutil.disk_usage(docker_data_root()).free < 40*1024**3:
            raise RuntimeError('less than 40GiB free on Docker data filesystem')
        names=checked(['docker','ps','-a','--format','{{.Names}}']).splitlines()
        if self.name in names:
            raise RuntimeError('task container name already exists; refuse to take over')
        for port in (self.port,self.port+1):
            check_loopback_port(port)
        # inspect fails if absent; --pull=never prevents an implicit large download.
        checked(['docker','image','inspect',IMAGE,'--format','{{.Id}}'])
        (self.output/'ownership.json').write_text(json.dumps({'name':self.name,'run_label':self.token,'image':IMAGE},indent=2)+'\n')
        try:
            started=subprocess.run(container_command(self.name,self.port,self.token,self.quality),text=True,capture_output=True,timeout=60)
        except subprocess.TimeoutExpired:
            self.recover_owned_id()
            raise RuntimeError('docker run timed out; owned-container state queried, no launch retry')
        ids=re.findall(r'(?m)^[a-f0-9]{64}$',started.stdout)
        if ids:self.cid=ids[-1]
        if started.returncode:
            if self.cid is None:self.recover_owned_id()
            raise RuntimeError('task container startup failed: '+started.stderr[:600])
        if self.cid is None:
            self.recover_owned_id()
            raise RuntimeError('task container ID was not returned; startup outcome uncertain')
        (self.output/'container-id.txt').write_text(self.cid+'\n')
        deadline=time.monotonic()+timeout
        last='starting'
        while time.monotonic()<deadline:
            state=checked(['docker','inspect',self.cid,'--format','{{.State.Running}}'])
            if state!='true':raise RuntimeError('task CARLA container exited')
            try:
                # A client created before the server listens may retain a
                # failed transport. Probe with a fresh client on every retry.
                client=carla.Client('127.0.0.1',self.port)
                client.set_timeout(2.)
                version=client.get_server_version()
                if version!='0.9.16':raise ValueError('unexpected server version '+version)
                break
            except RuntimeError as exc:
                last=str(exc)
            (self.output/'startup.json').write_text(json.dumps({'state':'starting','last_error':last}))
            time.sleep(2)
        else:
            raise TimeoutError('CARLA startup timeout: '+last)
        # Only this newly created dedicated server can be reached on these ports.
        client.set_timeout(120.)
        if not client.get_world().get_map().name.endswith(map_name):
            client.load_world(map_name)
        # This newly owned lane-survival world has no other traffic. Freeze
        # signals so different episode lengths cannot change paired images via
        # an unrelated traffic-light phase. This is not a compliance benchmark.
        world=client.get_world()
        lights=list(world.get_actors().filter('traffic.traffic_light'))
        if lights:
            lights[0].freeze(True)  # CARLA freezes all scene signals.
            for light in lights:light.set_state(carla.TrafficLightState.Green)
            deadline=time.monotonic()+10
            while not all(light.is_frozen() and light.get_state()==carla.TrafficLightState.Green for light in lights):
                if time.monotonic()>deadline:
                    raise TimeoutError('controlled signal state was not confirmed')
                world.wait_for_tick(2.)
        result={'state':'ready','server_version':version,'map':client.get_world().get_map().name,
                'container_id':self.cid,'port':self.port,'image':IMAGE,
                'quality':self.quality,'traffic_lights_fixed_green':len(lights),'traffic_compliance_evaluated':False}
        (self.output/'startup.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        return result

    def close(self):
        if self.cid is None:return
        # Only a CID returned from our own docker run is ever stopped.
        try:
            state=subprocess.run(['docker','inspect',self.cid,'--format','{{json .State}}'],
                                 text=True,capture_output=True,timeout=15)
            (self.output/'exit-state.json').write_text(state.stdout+state.stderr)
        except (subprocess.TimeoutExpired,OSError) as exc:
            (self.output/'exit-state.json').write_text('state collection failed: '+str(exc)+'\n')
        try:
            logs=subprocess.run(['docker','logs',self.cid],text=True,capture_output=True,timeout=15)
            (self.output/'server.log').write_text(logs.stdout+logs.stderr)
        except (subprocess.TimeoutExpired,OSError) as exc:
            (self.output/'server.log').write_text('log collection failed: '+str(exc)+'\n')
        try:
            probe=subprocess.run(['docker','exec',self.cid,'bash','-c',
                'for d in /workspace/CarlaUE4/Saved/Logs /home/carla/.config/Epic/CarlaUE4/Saved/Logs; do '
                'if [ -d "$d" ]; then find "$d" -maxdepth 1 -type f -name "*.log" -exec tail -n 160 {} \\;; fi; done'],
                text=True,capture_output=True,timeout=10)
            (self.output/'game.log').write_text(probe.stdout+probe.stderr)
        except (subprocess.TimeoutExpired,OSError) as exc:
            (self.output/'game.log').write_text('game log collection failed: '+str(exc)+'\n')
        stop=subprocess.run(['docker','stop','--time','15',self.cid],text=True,capture_output=True,timeout=30)
        remaining=checked(['docker','ps','-aq','--filter',f'id={self.cid}'])
        if remaining:
            info=subprocess.run(['docker','inspect',self.cid,'--format','{{index .Config.Labels "org.juliafun.run"}}'],
                                text=True,capture_output=True,timeout=20)
            if info.returncode==0:
                if info.stdout.strip()!=self.token:
                    raise RuntimeError('container ownership label mismatch; no further cleanup attempted')
                # --rm may remove it between inspect and rm. Read back absence
                # rather than treating a harmless "no such object" as a leak.
                subprocess.run(['docker','rm','-f',self.cid],text=True,capture_output=True,timeout=30)
            remaining=checked(['docker','ps','-aq','--filter',f'id={self.cid}'])
        (self.output/'cleanup.json').write_text(json.dumps({'container_id':self.cid,'stop_exit':stop.returncode,'remaining':remaining},indent=2)+'\n')
        if remaining:raise RuntimeError('task container cleanup not confirmed')
        self.cid=None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--client-path',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--name',default='juliafun-carla-0916-runtime')
    parser.add_argument('--port',type=int,default=25200)
    parser.add_argument('--map',default='Town01')
    parser.add_argument('--quality',choices=['Low','Epic'],default='Low')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    sys.path.insert(0,str(pathlib.Path(args.client_path).resolve()))
    import carla
    server=OwnedCarlaServer(args.name,args.port,args.output,args.quality)
    previous_handler=signal.getsignal(signal.SIGTERM)
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt('task launcher received SIGTERM')
    signal.signal(signal.SIGTERM,interrupt)
    try:
        server.start(carla,args.map)
        command=args.command[1:] if args.command[:1]==['--'] else args.command
        if command:
            return run_owned_command(command)
        return 0
    finally:
        try:
            server.close()
        except BaseException as exc:
            (server.output/'cleanup.json').write_text(json.dumps({'container_id':server.cid,
                'confirmed':False,'error':str(exc)},indent=2)+'\n')
            raise
        finally:
            signal.signal(signal.SIGTERM,previous_handler)


if __name__=='__main__':raise SystemExit(main())
