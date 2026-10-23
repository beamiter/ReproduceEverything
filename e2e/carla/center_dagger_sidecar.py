"""TRAIN-only current-state teacher labels; main action is always learner's."""
import argparse,json,pathlib,signal,sys
from ready_sidecar import ReadyEnvironment
from recovery_sidecar import RecoveryEnvironment
from sidecar import parse_args,emit_frame


class CenterDaggerEnvironment(ReadyEnvironment):
    MAX_RESETS=6
    def __init__(self,args,carla,manifest,output,**kwargs):
        if manifest.get('purpose')!='train_center_dagger':raise ValueError('TRAIN DAgger purpose required')
        count=manifest.get('dagger_max_resets',6)
        if count not in (2,4,6):raise ValueError('explicit2/4/6TRAIN learner reset allocation')
        self.MAX_RESETS=count
        super().__init__(args,carla,manifest,output,**kwargs)
    def reset_route(self,seed,case_id,mode):
        if mode!='collect':raise ValueError('DAgger training-only reset')
        frame=super().reset_route(seed,case_id,mode);return frame[:7]+((0.,0.,0.),frame[8])
    def advance(self,values):raise ValueError('no implicit teacher main action')
    def rollout(self,values):
        self.gate.require_main(self.last_snapshot.frame)
        if self.mode!='collect' or len(values)!=3 or self.main_steps>=200 or self.latest_metrics['terminal']:raise ValueError('bounded TRAIN learner rollout required')
        self.phase='control';self.main_steps+=1;self.action_index=self.main_steps;self.mode='infer'
        try:return RecoveryEnvironment.advance(self,values)
        finally:self.mode='collect'


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--catalog',required=True);p.add_argument('--audit-output',required=True);opts,rest=p.parse_known_args();args=parse_args(rest);import carla
    env=None;signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        env=CenterDaggerEnvironment(args,carla,json.loads(pathlib.Path(opts.catalog).read_text()),opts.audit_output,prep_ticks=32,rollin_deadline=28);env.activate();print('READY JFRECOVERY1 '+args.version,flush=True)
        for line in sys.stdin:
            parts=line.split()
            if parts[:1]==['RESET_RECOVERY'] and len(parts)==4:frame=env.reset_route(int(parts[1]),parts[2],parts[3])
            elif parts==['PREP_STATUS']:print(f'PREPSTATUS {int(env.gate.ready)} {env.gate.ticks} {env.last_snapshot.frame}',flush=True);continue
            elif parts==['LABEL_INFO']:print('LABELINFO '+' '.join(str(x) for x in env.teacher_info()),flush=True);continue
            elif parts[:1]==['ROLL'] and len(parts)==4:frame=env.rollout(tuple(float(x) for x in parts[1:]))
            elif parts==['CLOSE']:env.close();env=None;print('CLOSED',flush=True);break
            else:raise ValueError('TRAIN reset/status/label/explicit learnerROLL/close only;teacherSTEP forbidden')
            emit_frame(frame,sys.stdout.buffer);r=env.latest_metrics;print('RECOVERY '+' '.join(str(x) for x in (env.case['command'],r['s'],r['total'],r['goal_distance'],r['signed_cte'],r['signed_heading'],r['recovery_time'],r['terminal'],*env.applied_control)),flush=True)
    finally:
        if env is not None:env.close()


if __name__=='__main__':main()
