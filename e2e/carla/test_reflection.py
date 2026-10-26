import copy, unittest
from reflection_experiment import gate

class ReflectionGateTests(unittest.TestCase):
    def fixture(self):
        def arm(mae):
            return {'final': {'development': {'parts': {s:dict(samples=20,steer_mae=mae,steer_max=.1,
                drive_mae=.02,obvious_wrong_sign=0) for s in ('left','right')}}}}
        return [arm(.05),arm(.035)]

    def test_both_sides_required(self):
        r=self.fixture();self.assertTrue(gate(r)['accepted'])
        r[1]['final']['development']['parts']['right']['steer_mae']=.05
        self.assertFalse(gate(r)['accepted'])

    def test_safety_and_amplitude_gates(self):
        for field,value in [('samples',19),('steer_max',.151),('drive_mae',.041),('obvious_wrong_sign',1)]:
            with self.subTest(field=field):
                r=self.fixture();r[1]['final']['development']['parts']['left'][field]=value
                self.assertFalse(gate(r)['accepted'])

    def test_no_mutation(self):
        r=self.fixture();old=copy.deepcopy(r);gate(r);self.assertEqual(r,old)

if __name__=='__main__': unittest.main()
