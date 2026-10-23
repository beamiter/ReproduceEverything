import random,unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from camera_probe import WEATHER_FIELDS,weather_values
from ready_sidecar import ReadyEnvironment
from weather_contract import validate_weather_contract,apply_weather_contract


class CompleteWeatherTests(unittest.TestCase):
    def contract(self):return dict(version='complete-v1',values={k:float(i) for i,k in enumerate(WEATHER_FIELDS)})
    def test_all_fields_are_independent_of_map_defaults_and_original_is_preserved(self):
        a=NS(**{k:40. for k in WEATHER_FIELDS});b=NS(**{k:0. for k in WEATHER_FIELDS});c=self.contract()
        self.assertEqual(weather_values(apply_weather_contract(a,c)),weather_values(apply_weather_contract(b,c)));self.assertEqual(a.wind_intensity,40.);self.assertEqual(b.wind_intensity,0.)
    def test_partial_unknown_and_nonfinite_contracts_fail_before_preparation(self):
        for change in ('missing','extra','nan','version'):
            c=self.contract()
            if change=='missing':del c['values']['precipitation_deposits']
            if change=='extra':c['values']['unknown']=1
            if change=='nan':c['values']['wind_intensity']=float('nan')
            if change=='version':c['version']='unversioned'
            with self.assertRaises(ValueError):validate_weather_contract(c)
    def test_ready_hook_uses_complete_contract_without_rng_or_map_inheritance(self):
        e=object.__new__(ReadyEnvironment);e.weather_contract=self.contract();e.world=NS(get_weather=lambda:NS(**{k:-123. for k in WEATHER_FIELDS}));a=e.seeded_weather(random.Random(1));b=e.seeded_weather(random.Random(2));self.assertEqual(weather_values(a),weather_values(b));self.assertEqual(weather_values(a),e.weather_contract['values'])
    def test_unsupported_weather_field_does_not_silently_skip(self):
        with self.assertRaises(ValueError):apply_weather_contract(NS(),self.contract())
    def test_partial_contract_is_rejected_before_environment_setup(self):
        with patch('ready_sidecar.DirectedEnvironment.__init__') as setup:
            with self.assertRaises(ValueError):ReadyEnvironment(None,None,dict(weather_contract=dict(version='complete-v1',values={})),'.')
            setup.assert_not_called()


if __name__=='__main__':unittest.main()
