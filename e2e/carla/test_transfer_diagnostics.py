import unittest
from transfer_diagnostics import state_match,appearance_gate

class TransferDiagnosticsTests(unittest.TestCase):
    def test_matching_requires_geometry_speed_and_label_history(self):
        state=dict(route_s=3.,cte=.1,heading=.01,speed=2.,teacher_steer=.2)
        self.assertTrue(state_match(state,state))
        for key,delta in [('route_s',.006),('cte',.006),('heading',.001),('speed',.011),('teacher_steer',.003)]:
            self.assertFalse(state_match(state,dict(state,**{key:state[key]+delta})))
    def test_appearance_gate_requires_effect_size_and_multiple_routes(self):
        self.assertFalse(appearance_gate([],4))
        self.assertFalse(appearance_gate([.1]*20,1))
        self.assertFalse(appearance_gate([.01]*20,4))
        self.assertFalse(appearance_gate([.04]*20,4))
        self.assertTrue(appearance_gate([.06]*10+[.01]*10,2))

if __name__=='__main__':unittest.main()
