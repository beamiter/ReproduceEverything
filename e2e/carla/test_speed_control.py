import copy,unittest
from analyze_speed_control import classify
from speed_control_sidecar import SpeedControlEnvironment
from ready_policy_sidecar import ReadyPolicyEnvironment
from unittest.mock import patch


class SpeedControlTests(unittest.TestCase):
    def test_decision_requires_all_attempts_and_valid_pairs(self):
        a=[dict(success=False,speed_mae=.5)]*4;b=[dict(success=False,speed_mae=.1)]*4
        self.assertEqual(classify(True,a,b),'speed_improved_but_longitudinal_error_alone_insufficient')
        self.assertEqual(classify(False,a,b),'inconclusive_pair_or_readiness_failure')
        with self.assertRaises(ValueError):classify(True,a,b[:3])

    def test_hybrid_goal_gate_not_neural_upgrade(self):
        a=[dict(success=False,speed_mae=.5)]*4;b=[dict(success=True,speed_mae=.1)]*4
        self.assertEqual(classify(True,a,b),'hybrid_DEV_goal_gate_passed_not_neural_E2E')
        b=[dict(success=False,speed_mae=.4)]*4
        self.assertEqual(classify(True,a,b),'hybrid_goal_gate_failed_no_predefined_speed_effect')

    def test_explicit_scope_before_native_construction(self):
        for m in ({},{'purpose':'speed_control_DEV','study_max_resets':9}):
            with self.assertRaises(ValueError):SpeedControlEnvironment(None,None,m,None)

    def test_weather_readback_failure_before_return(self):
        from camera_probe import WEATHER_FIELDS
        e=object.__new__(SpeedControlEnvironment);e.weather_contract=dict(version='complete-v1',values={k:0. for k in WEATHER_FIELDS});e.last_audit={'weather':dict(e.weather_contract['values'])}
        with patch.object(ReadyPolicyEnvironment,'on_camera_capture'):
            e.on_camera_capture(None,None,None)
            e.last_audit['weather']['wind_intensity']=30.
            with self.assertRaises(RuntimeError):e.on_camera_capture(None,None,None)


if __name__=='__main__':unittest.main()
