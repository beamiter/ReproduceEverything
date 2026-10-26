"""Atomic experiment lifecycle, independent of immutable protocol/source contracts."""
import argparse, contextlib, datetime, json, math, os, pathlib, subprocess, tempfile, time, uuid


def atomic_json(path, value):
    path=pathlib.Path(path)
    text=json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            f.write(text);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
        if os.name=='posix':
            directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(directory)
            finally:os.close(directory)
    finally:
        if os.path.exists(name):os.unlink(name)


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def git_state(repo):
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    dirty=bool(subprocess.check_output(['git','status','--porcelain=v1'],cwd=repo,text=True).strip())
    return sha,not dirty


class ExperimentStatus:
    """run-status.json is authoritative; mirrors carry the same run_id/revision.

    Each JSON is individually atomic. Multiple paths are not a filesystem-wide
    transaction: read canonical state or use repair_mirrors after interrupted I/O.
    """
    def __init__(self,root,repo,progress_path=None,result_path=None):
        self.root=pathlib.Path(root).resolve();self.repo=pathlib.Path(repo).resolve()
        self.path=self.root/'run-status.json';self.lock=self.root/'.execution.lock'
        self.progress=pathlib.Path(progress_path).resolve() if progress_path else self.root/'progress.json'
        self.result=pathlib.Path(result_path).resolve() if result_path else self.root/'result.json'
        if len({self.path,self.progress,self.result})!=3:raise ValueError('distinct canonical/progress/result paths required')
        self.value=None;self.owns_lock=False

    def _write(self,**fields):
        value=dict(self.value or {});value.update(fields)
        value.update(revision=value.get('revision',0)+1,updated_at=now())
        value['running']=value['status']=='running';value['terminal']=value['status'] in ('completed','failed','interrupted')
        value['stage']=value['status'] if value['terminal'] else value['phase']
        value['current_sha']=value.get('commit_sha') or value['source_sha']
        atomic_json(self.path,value)
        self.value=value  # canonical succeeded even if an optional mirror fails
        self.repair_mirrors()

    def repair_mirrors(self):
        value=json.loads(self.path.read_text())
        atomic_json(self.progress,value);atomic_json(self.result,value)
        self.value=value
        return value

    def begin(self):
        self.root.mkdir(parents=True,exist_ok=True)
        if self.path.exists():raise ValueError('existing lifecycle; no restart or concurrent execution')
        fd=os.open(self.lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);self.owns_lock=True
        os.close(fd)
        try:
            sha,clean=git_state(self.repo)
            self.value=dict(schema=1,run_id=uuid.uuid4().hex,revision=0,source_sha=sha,commit_sha=None,
                source_worktree_clean=clean,canonical_status=str(self.path),progress_path=str(self.progress),result_path=str(self.result),
                started_at=now(),finished_at=None,phase='validate',status='running',outcome=None)
            self._write()
        except BaseException as error:
            # Canonical state may exist even when a mirror could not be written.
            # Leave a terminal canonical failure rather than a false active run.
            if self.value and self.path.exists() and not self.value.get('terminal',False):
                try:self.fail(error)
                except OSError:pass
            self.release();raise

    def phase(self,name,**details):
        if self.value['terminal']:raise ValueError('terminal lifecycle cannot run again')
        self._write(phase=name,details=details)

    def heartbeat(self,**details):self.phase(self.value['phase'],**details)

    def complete(self,outcome,summary=None):
        if self.value['terminal']:raise ValueError('terminal lifecycle already written')
        sha,clean=git_state(self.repo)
        commit=sha if clean and self.value['source_worktree_clean'] and sha==self.value['source_sha'] else None
        self._write(status='completed',phase='complete',outcome=outcome,summary=summary or {},commit_sha=commit,finished_at=now())

    def fail(self,error):
        if self.value['terminal']:raise ValueError('terminal lifecycle already written')
        interrupted=isinstance(error,(KeyboardInterrupt,SystemExit))
        self._write(status='interrupted' if interrupted else 'failed',phase='interrupted' if interrupted else 'failed',
            failed_phase=self.value['phase'],outcome='interrupted' if interrupted else 'execution_error',
            error=dict(type=type(error).__name__,message=str(error)[:4096]),finished_at=now())

    def release(self):
        if self.owns_lock:
            self.lock.unlink(missing_ok=True);self.owns_lock=False

    @contextlib.contextmanager
    def execution(self):
        self.begin()
        try:
            yield self
            if not self.value['terminal']:raise RuntimeError('workflow returned without terminal completion')
        except BaseException as error:
            if not self.value['terminal']:self.fail(error)
            raise
        finally:self.release()

    @classmethod
    def load(cls,root,repo):
        path=pathlib.Path(root).resolve()/'run-status.json';value=json.loads(path.read_text())
        result=cls(root,repo,value['progress_path'],value['result_path']);result.value=value
        return result

    def finalize_commit(self):
        if not self.value['terminal']:raise ValueError('cannot finalize an active run')
        sha,clean=git_state(self.repo)
        if not clean:raise ValueError('clean committed worktree required')
        self._write(commit_sha=sha,worktree_clean=True)
        return self.value

    def run_command(self,command,max_seconds=600,analysis_name=None,poll_seconds=2):
        """Track an existing immutable experiment/check command; never retry it.

        The command owns its model/data contracts. This supervisor does not waive
        their hash checks, change their budgets, or substitute a mock experiment.
        """
        if not command or not math.isfinite(max_seconds) or not math.isfinite(poll_seconds) or max_seconds<=0 or poll_seconds<=0:
            raise ValueError('bounded explicit command required')
        if (self.root/'fits').exists() or (self.root/'training-result.json').exists():
            raise ValueError('existing experiment output; no restart')
        if analysis_name and (pathlib.Path(analysis_name).is_absolute() or '..' in pathlib.Path(analysis_name).parts):
            raise ValueError('analysis must be inside owned run directory')
        with self.execution():
            self.phase('command',command=list(command),log=str(self.root/'runner.log'))
            child=None;started=time.monotonic()
            with (self.root/'runner.log').open('w') as log:
                try:
                    child=subprocess.Popen(command,cwd=self.repo,stdout=log,stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        elapsed=time.monotonic()-started
                        self.heartbeat(elapsed_seconds=elapsed,child_pid=child.pid)
                        if elapsed>max_seconds:raise TimeoutError('supervisor wall budget; no automatic retry')
                        time.sleep(poll_seconds)
                    if child.returncode:raise RuntimeError('command exited '+str(child.returncode)+'; see runner.log')
                finally:
                    if child is not None and child.poll() is None:
                        child.terminate()
                        try:child.wait(timeout=15)
                        except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
            self.phase('analysis')
            if analysis_name:
                analysis=json.loads((self.root/analysis_name).read_text())
                if not isinstance(analysis.get('accepted'),bool):raise ValueError('analysis missing boolean accepted')
                self.complete('gate_passed' if analysis['accepted'] else 'gate_failed',analysis)
            else:self.complete('command_completed',dict(exit=0,wall_seconds=time.monotonic()-started))
        return self.value


def normalize_legacy_pair(progress_path,result_path,backup):
    """Repair only proven completed metadata; retain all original metric fields."""
    progress_path=pathlib.Path(progress_path);result_path=pathlib.Path(result_path);backup=pathlib.Path(backup)
    pair=[json.loads(p.read_text()) for p in (progress_path,result_path)]
    for v in pair:
        marker=v.get('status',v.get('stage',''))
        if not marker.startswith(('complete','failed','interrupted')):raise ValueError('legacy lifecycle is not proven terminal')
    shas={v['commit_sha'] for v in pair if v.get('commit_sha')}
    if len(shas)!=1:raise ValueError('legacy terminal commits differ or are missing')
    sha=shas.pop();revision=uuid.uuid4().hex;backup.mkdir(parents=True,exist_ok=True)
    for p,v in zip((progress_path,result_path),pair):
        saved=backup/p.name
        if saved.exists():raise ValueError('preserve previous repair backup')
        atomic_json(saved,v)
    for v in pair:
        if v.get('current_sha') and v['current_sha']!=sha:v.setdefault('execution_source_sha',v['current_sha'])
        v.update(current_sha=sha,commit_sha=sha,running=False,terminal=True,status_revision=revision)
    atomic_json(backup/'repaired-pair.json',dict(progress=pair[0],result=pair[1]))
    atomic_json(progress_path,pair[0]);atomic_json(result_path,pair[1])
    return pair


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',required=True);a.add_argument('--repo',default='.')
    a.add_argument('--repair-mirrors',action='store_true');a.add_argument('--finalize-commit',action='store_true')
    a.add_argument('--progress-path');a.add_argument('--result-path');a.add_argument('--max-seconds',type=float,default=600)
    a.add_argument('--analysis-name');a.add_argument('command',nargs=argparse.REMAINDER);o=a.parse_args()
    if o.command:
        command=o.command[1:] if o.command[0]=='--' else o.command
        if o.repair_mirrors or o.finalize_commit:a.error('execution and metadata repair are separate actions')
        state=ExperimentStatus(o.root,o.repo,o.progress_path,o.result_path)
        state.run_command(command,o.max_seconds,o.analysis_name)
    else:
        state=ExperimentStatus.load(o.root,o.repo)
        if o.finalize_commit:state.finalize_commit()
        elif o.repair_mirrors:state.repair_mirrors()
    print(json.dumps(state.value,indent=2))
