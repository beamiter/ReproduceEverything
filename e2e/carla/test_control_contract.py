import math,unittest
from types import SimpleNamespace as NS
from sidecar import bounded_control,clipped_control
from recovery_sidecar import RecoveryEnvironment

class ControlContractTests(unittest.TestCase):
    def test_static_desired_has_no_controller_history(self):
        raw=(.4,.8,0.)
        self.assertEqual(clipped_control(raw),(.4,.6,0.))
        commands=[bounded_control(raw,p,.05)[0] for p in (-.3,0.,.3)]
        self.assertAlmostEqual(commands[-1]-commands[0],.6)
        self.assertEqual(clipped_control(raw),(.4,.6,0.))
    def test_static_and_rate_split_preserves_legacy_valid_controls(self):
        def legacy(v,p,dt):
            s,t,b=v;s=max(-.7,min(.7,s));s=max(p-1.5*dt,min(p+1.5*dt,s))
            t,b=max(0.,min(.6,t)),max(0.,min(1.,b))
            return s,0. if b>0 else t,b
        for p in (-.7,-.3,0.,.3,.7):
            for v in [(-2.,.8,0.),(.4,.2,.1),(2.,0.,2.),(0.,-.2,-.1)]:
                self.assertEqual(bounded_control(v,p,.05),legacy(v,p,.05))
    def test_invalid_hidden_state_is_rejected(self):
        for previous,dt,rate in [(math.nan,.05,1.5),(.8,.05,1.5),(0.,0.,1.5),(0.,.05,math.inf)]:
            with self.assertRaises(ValueError):bounded_control((0.,0.,0.),previous,dt,rate)
    def test_zero_rate_preserves_legacy_steering_hold(self):
        self.assertEqual(bounded_control((.4,.2,0.),-.1,.05,0.),(-.1,.2,0.))
    def test_information_query_cannot_run_in_inference(self):
        env=object.__new__(RecoveryEnvironment);env.mode='infer'
        with self.assertRaises(ValueError):env.teacher_info()
    def test_virtual_query_does_not_mutate_real_ledger_or_tick(self):
        env=object.__new__(RecoveryEnvironment);env.mode='collect';env.previous_steer=.1;env.applied_control=(.1,.2,0.)
        env.previous_s=3.;env.args=NS(dt=.05);env.last_snapshot=NS(frame=12);env.world=NS(get_snapshot=lambda:NS(frame=12))
        env.teacher_desired_control=lambda:(.4,.2,0.)
        info=env.teacher_info(-.3)
        self.assertEqual(info[0:6],(.4,.2,0.,.4,.2,0.))
        self.assertEqual((env.previous_steer,env.applied_control),(.1,(.1,.2,0.)))
        self.assertEqual(info[-2:],(12,3.))
        self.assertAlmostEqual(info[6],-.225)

if __name__=='__main__':unittest.main()
