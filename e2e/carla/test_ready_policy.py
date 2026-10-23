import unittest
from unittest.mock import patch
from ready_gate import ReadyGate
from ready_policy_sidecar import ReadyPolicyEnvironment
from recovery_sidecar import RecoveryEnvironment


class ReadyPolicyTests(unittest.TestCase):
    def environment(self):
        env=object.__new__(ReadyPolicyEnvironment);env.gate=ReadyGate(32);env.last_snapshot=type('S',(),{'frame':3})();env.main_steps=0;env.mode='infer';env.latest_metrics={'terminal':0};return env

    def test_no_main_before_ready_and_no_teacher_query(self):
        env=self.environment()
        with patch.object(RecoveryEnvironment,'advance') as native:
            with self.assertRaises(ValueError):env.advance((0.,.2,0.))
            native.assert_not_called()
        with self.assertRaises(ValueError):env.teacher_info()
        self.assertEqual(env.main_steps,0)

    def test_only_explicit_inference_controls_after_ready(self):
        env=self.environment()
        for i in range(3):env.gate.observe(i+1,[],True)
        with patch.object(RecoveryEnvironment,'advance',return_value='feedback') as native:
            self.assertEqual(env.advance((.1,.2,0.)),'feedback');native.assert_called_once_with(env,(.1,.2,0.))
        self.assertEqual(env.main_steps,1)
        with self.assertRaises(ValueError):env.advance(())
        env.mode='collect'
        with self.assertRaises(ValueError):env.advance((0.,.2,0.))

    def test_main_cap_and_terminal_do_not_refund_budget(self):
        env=self.environment()
        for i in range(3):env.gate.observe(i+1,[],True)
        env.main_steps=200
        with self.assertRaises(ValueError):env.advance((0.,.2,0.))
        self.assertEqual(env.main_steps,200)
        env.main_steps=1;env.latest_metrics={'terminal':3}
        with self.assertRaises(ValueError):env.advance((0.,.2,0.))
        self.assertEqual(ReadyPolicyEnvironment.MAX_RESETS,24)


if __name__=='__main__':unittest.main()
