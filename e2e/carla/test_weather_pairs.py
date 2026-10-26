import unittest
from weather_contract import validate_weather_contract
from camera_probe import WEATHER_FIELDS
from weather_pair_sidecar import weather_readback_difference,WeatherPairEnvironment,weather_case_id
from analyze_weather_pairs import decision

class WeatherPairTests(unittest.TestCase):
    def pairs(self,left,right):return [dict(side=s,repeat=r,delta=left if s=='left' else right) for s in ('left','right') for r in (1,2)]
    def test_support_requires_both_left_repeats_and_no_right_regression(self):
        self.assertEqual(decision(self.pairs(-.04,0.)),'supports_local_weather_bundle_effect');self.assertEqual(decision(self.pairs(-.04,.02)),'mixed_or_inconclusive')
    def test_no_effect_is_strict_and_missing_pairs_do_not_vacuously_pass(self):
        self.assertEqual(decision(self.pairs(.005,-.006)),'no_large_weather_effect_in_this_diagnostic');self.assertEqual(decision(self.pairs(.01,0)),'mixed_or_inconclusive')
        with self.assertRaises(ValueError):decision([])
    def test_readback_not_configuration_is_required(self):
        c=dict(version='complete-v1',values={k:0. for k in WEATHER_FIELDS});self.assertEqual(weather_readback_difference(c['values'],c),0.);bad=dict(c['values'],precipitation_deposits=40.)
        with self.assertRaises(RuntimeError):weather_readback_difference(bad,c)
        with self.assertRaises(ValueError):weather_readback_difference({},c)
    def test_readback_rejects_nonfinite_nonnumeric_and_boolean_values(self):
        contract=dict(version='complete-v1',values={k:0. for k in WEATHER_FIELDS})
        for field in WEATHER_FIELDS:
            for value in (float('nan'),float('inf'),float('-inf'),True,False,'0',None):
                with self.subTest(field=field,value=value):
                    actual=dict(contract['values']);actual[field]=value
                    with self.assertRaises(ValueError):weather_readback_difference(actual,contract)
        for actual in (None,[],list(WEATHER_FIELDS)):
            with self.subTest(actual=actual):
                with self.assertRaises(ValueError):weather_readback_difference(actual,contract)

    def test_model_actions_and_inference_mode_are_forbidden(self):
        e=object.__new__(WeatherPairEnvironment)
        with self.assertRaises(ValueError):e.advance((0.,.2,0.))
        with self.assertRaises(ValueError):e.reset_route(1,'case','infer')
    def test_ids_match_existing_recovery_wire_protocol(self):
        import re
        for s in ('left','right'):
            for p in ('Town01_saved_full','Town02_saved_full'):self.assertRegex(weather_case_id(s,p),r'^[a-z_]+$')
        with self.assertRaises(ValueError):weather_case_id('left','unregistered')

if __name__=='__main__':unittest.main()
