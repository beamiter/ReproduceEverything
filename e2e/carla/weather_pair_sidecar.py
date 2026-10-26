"""Eight weather-paired DEV resets; teacher-only actuation and readback-gated weather."""
import argparse,json,pathlib,signal,sys,math
from ready_sidecar import ReadyEnvironment
from sidecar import parse_args,emit_frame
from weather_contract import validate_weather_contract

def weather_case_id(side,profile):
    if side not in ('left','right') or profile not in ('Town01_saved_full','Town02_saved_full'):raise ValueError('fixed weather pairing scope')
    return 'weather_'+side+('_aligned' if profile=='Town01_saved_full' else '_inherited')


def weather_readback_difference(actual,declared):
    values=validate_weather_contract(declared)['values']
    if not isinstance(actual,dict) or set(actual)!=set(values):raise ValueError('installed/readback weather fields differ from full contract')
    if any(isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) for value in actual.values()):
        raise ValueError('finite numeric weather readback values required')
    delta=max(abs(actual[k]-values[k]) for k in values)
    if delta>1e-4:raise RuntimeError('actual weather does not match full declared profile')
    return delta


class WeatherPairEnvironment(ReadyEnvironment):
    MAX_RESETS=8
    def __init__(self,args,carla,manifest,output,**kwargs):
        if manifest.get('purpose')!='weather_pair_DEV' or len(manifest['cases'])!=4:raise ValueError('explicit weatherDEV allocation required')
        for c in manifest['cases']:validate_weather_contract(c['weather_contract'])
        super().__init__(args,carla,manifest,output,**kwargs)
    def reset_route(self,seed,case_id,mode):
        if mode!='collect':raise ValueError('teacher-only weather diagnostic')
        self.weather_contract=validate_weather_contract(self.cases[case_id]['weather_contract'])
        return super().reset_route(seed,case_id,mode)
    def on_camera_capture(self,image,snapshot,stats):
        super().on_camera_capture(image,snapshot,stats)
        self.last_audit['weather_contract_max_delta']=weather_readback_difference(self.last_audit['weather'],self.weather_contract)
    def advance(self,values):
        if values:raise ValueError('model controls forbidden in teacher weather diagnostic')
        return super().advance(values)
    def teacher_step(self):
        self.gate.require_main(self.last_snapshot.frame)
        if self.main_steps>=20 or self.latest_metrics['terminal']:raise ValueError('20teacher-step cap/terminal')
        self.phase='control';self.main_steps+=1;self.action_index=self.main_steps
        return self.advance(())


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--catalog',required=True);p.add_argument('--audit-output',required=True);o,rest=p.parse_known_args();args=parse_args(rest);import carla
    env=None;signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        env=WeatherPairEnvironment(args,carla,json.loads(pathlib.Path(o.catalog).read_text()),o.audit_output,prep_ticks=32,rollin_deadline=28);env.activate();print('READY JFRECOVERY1 '+args.version,flush=True)
        for line in sys.stdin:
            parts=line.split()
            if parts[:1]==['RESET_RECOVERY'] and len(parts)==4:frame=env.reset_route(int(parts[1]),parts[2],parts[3])
            elif parts==['PREP_STATUS']:print(f'PREPSTATUS {int(env.gate.ready)} {env.gate.ticks} {env.last_snapshot.frame}',flush=True);continue
            elif parts==['LABEL_INFO']:print('LABELINFO '+' '.join(str(x) for x in env.teacher_info()),flush=True);continue
            elif parts==['STEP']:frame=env.teacher_step()
            elif parts==['CLOSE']:env.close();env=None;print('CLOSED',flush=True);break
            else:raise ValueError('teacher reset/status/label/STEP/close only;modelROLL forbidden')
            emit_frame(frame,sys.stdout.buffer);r=env.latest_metrics;print('RECOVERY '+' '.join(str(x) for x in (env.case['command'],r['s'],r['total'],r['goal_distance'],r['signed_cte'],r['signed_heading'],r['recovery_time'],r['terminal'],*env.applied_control)),flush=True)
    finally:
        if env is not None:env.close()


if __name__=='__main__':main()
