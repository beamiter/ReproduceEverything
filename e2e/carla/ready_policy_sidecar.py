"""Explicit teacher preparation -> inference-only policy actuation boundary."""
import argparse,json,pathlib,signal,sys
from ready_sidecar import ReadyEnvironment
from recovery_sidecar import RecoveryEnvironment
from sidecar import parse_args,emit_frame


class ReadyPolicyEnvironment(ReadyEnvironment):
    MAX_RESETS=24
    MAX_MAIN_STEPS=200

    def reset_route(self,seed,case_id,mode):
        if mode!='infer':raise ValueError('main policy evaluation is inference only')
        frame=super().reset_route(seed,case_id,'collect')
        self.mode='infer'
        self.preparation_result.update(main_driver='Julia frozen policy or declared simple control',
            preparation_driver='teacher+explicit artificial initialization',teacher_queries_in_main=False,
            policy_location='Julia process; no model in sidecar',model_loaded_in_sidecar=False)
        (self.audit_root/'ready.json').write_text(json.dumps(self.preparation_result,indent=2,sort_keys=True)+'\n')
        # No teacher labels cross the inference transport, including first frame.
        return frame[:7]+((0.,0.,0.),frame[8])

    def teacher_info(self,*args,**kwargs):
        raise ValueError('teacher labels prohibited in policy evaluation')

    def advance(self,values):
        self.gate.require_main(self.last_snapshot.frame)
        if self.mode!='infer' or values is None or len(values)!=3:
            self.emergency_stop('missing_explicit_inference_action')
            raise ValueError('explicit inference action required')
        if self.main_steps>=self.MAX_MAIN_STEPS or self.latest_metrics['terminal']:
            raise ValueError('main step cap or physical terminal')
        self.phase='control';self.main_steps+=1;self.action_index=self.main_steps
        return RecoveryEnvironment.advance(self,values)


def main(environment_class=ReadyPolicyEnvironment):
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--catalog',required=True);p.add_argument('--audit-output',required=True);opts,rest=p.parse_known_args();args=parse_args(rest)
    import carla
    env=None;signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        env=environment_class(args,carla,json.loads(pathlib.Path(opts.catalog).read_text()),opts.audit_output,prep_ticks=32,rollin_deadline=28);env.activate();print('READY JFRECOVERY1 '+args.version,flush=True)
        for line in sys.stdin:
            parts=line.split()
            if parts[:1]==['RESET_RECOVERY'] and len(parts)==4:frame=env.reset_route(int(parts[1]),parts[2],parts[3])
            elif parts==['PREP_STATUS']:
                print(f'PREPSTATUS {int(env.gate.ready)} {env.gate.ticks} {env.last_snapshot.frame}',flush=True);continue
            elif parts[:1]==['STEP'] and len(parts)==4:frame=env.advance(tuple(float(x) for x in parts[1:]))
            elif parts==['EMERGENCY_STOP']:
                if not env.emergency_stop('client_input_fault'):raise RuntimeError('brake submission unconfirmed')
                print('STOPPED',flush=True);continue
            elif parts==['CLOSE']:env.close();env=None;print('CLOSED',flush=True);break
            else:raise ValueError('policy transport forbids teacher queries,implicitSTEP and trainingROLLOUT')
            emit_frame(frame,sys.stdout.buffer);r=env.latest_metrics
            print('RECOVERY '+' '.join(str(x) for x in (env.case['command'],r['s'],r['total'],r['goal_distance'],r['signed_cte'],r['signed_heading'],r['recovery_time'],r['terminal'],*env.applied_control)),flush=True)
    finally:
        if env is not None:env.close()


if __name__=='__main__':main()
