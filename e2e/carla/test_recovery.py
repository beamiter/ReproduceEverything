import unittest,math,json,pathlib
from types import SimpleNamespace
from recovery_experiment import scenarios
from recovery_sidecar import RecoveryEnvironment
from sidecar import bounded_control

class RecoveryContracts(unittest.TestCase):
    def test_bundled_road_has_no_junction_and_same_lane(self):
        d=json.loads((pathlib.Path(__file__).parent/'scenarios/recovery-road.json').read_text())
        self.assertEqual(d['map'],'Town01');points=d['cases'][0]['points']
        self.assertTrue(all(p['road']==0 and p['lane']==-1 and not p['junction'] for p in points))
        self.assertGreaterEqual(points[-1]['s'],32.)
        self.assertTrue(all(a['s']<b['s'] for a,b in zip(points,points[1:])))

    def test_predeclared_case_splits(self):
        g=scenarios();self.assertEqual([len(g[k]) for k in ('train','validation','test')],[13,7,9])
        for k,cases in g.items():
            self.assertEqual(len({c['id'] for c in cases}),len(cases))
            self.assertTrue(all(abs(c['initial_offset_m'])<=.6 and abs(c['initial_yaw_deg'])<=4 for c in cases))
        train={(c['initial_offset_m'],c['initial_yaw_deg']) for c in g['train']}
        test={(c['initial_offset_m'],c['initial_yaw_deg']) for c in g['test']}
        self.assertEqual(train & test,{(0.,0.)}) # center intentionally shared, seed/episode distinct
    def test_dagger_is_training_only(self):
        env=object.__new__(RecoveryEnvironment);env.mode='infer'
        with self.assertRaises(ValueError):env.rollout((0.,.2,0.))
    def test_steer_sign_reflection_commutes_with_limiter(self):
        for steer,previous in ((.2,.04),(-.4,-.1),(.05,-.02)):
            a=bounded_control((steer,.2,0.),previous,.05)
            b=bounded_control((-steer,.2,0.),-previous,.05)
            self.assertAlmostEqual(a[0],-b[0]);self.assertEqual(a[1:],b[1:])
    def test_teacher_recommendation_not_executed_by_rollout(self):
        env=object.__new__(RecoveryEnvironment);env.mode='collect';calls=[]
        env.advance=lambda values:(calls.append((env.mode,values)) or 'frame')
        self.assertEqual(env.rollout((.1,.2,0.)),'frame')
        self.assertEqual(calls,[('infer',(.1,.2,0.))]);self.assertEqual(env.mode,'collect')
if __name__=='__main__':unittest.main()
