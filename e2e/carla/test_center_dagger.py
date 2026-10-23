import unittest
from unittest.mock import patch
from types import SimpleNamespace
from center_dagger_sidecar import CenterDaggerEnvironment
from ready_gate import ReadyGate
from recovery_sidecar import RecoveryEnvironment


class CenterDaggerTests(unittest.TestCase):
    def env(self):
        e=object.__new__(CenterDaggerEnvironment);e.gate=ReadyGate(32);e.last_snapshot=SimpleNamespace(frame=3);e.mode='collect';e.main_steps=0;e.latest_metrics={'terminal':0};return e
    def test_training_purpose_and_ready_required(self):
        with self.assertRaises(ValueError):CenterDaggerEnvironment(None,None,{},'/tmp')
        e=self.env()
        with self.assertRaises(ValueError):e.rollout((0.,.2,0.))
        with self.assertRaises(ValueError):e.advance(())
    def test_explicit_two_reset_supplement_allocation(self):
        with patch('center_dagger_sidecar.ReadyEnvironment.__init__',return_value=None):
            e=CenterDaggerEnvironment(None,None,dict(purpose='train_center_dagger',dagger_max_resets=2),'/tmp');self.assertEqual(e.MAX_RESETS,2)
            with self.assertRaises(ValueError):CenterDaggerEnvironment(None,None,dict(purpose='train_center_dagger',dagger_max_resets=3),'/tmp')
    def test_only_learner_controls_cross_main_and_mode_restores(self):
        e=self.env()
        for i in range(3):e.gate.observe(i+1,[],True)
        def native(obj,values):self.assertEqual(obj.mode,'infer');self.assertEqual(values,(.1,.2,0.));return 'feedback'
        with patch.object(RecoveryEnvironment,'advance',side_effect=native):self.assertEqual(e.rollout((.1,.2,0.)),'feedback')
        self.assertEqual(e.mode,'collect');self.assertEqual(e.main_steps,1)
        with patch.object(RecoveryEnvironment,'advance',side_effect=RuntimeError('fixture')):
            with self.assertRaises(RuntimeError):e.rollout((.1,.2,0.))
        self.assertEqual(e.mode,'collect')
    def test_caps_are_not_refunded_or_teacher_bypassed(self):
        e=self.env()
        for i in range(3):e.gate.observe(i+1,[],True)
        e.main_steps=200
        with self.assertRaises(ValueError):e.rollout((0.,.2,0.))
        self.assertEqual(e.main_steps,200)
        with self.assertRaises(ValueError):e.teacher_step()


if __name__=='__main__':unittest.main()
