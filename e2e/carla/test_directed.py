import copy,unittest
from directed_experiment import directed_catalog,algorithm_ast
from directed_sidecar import DirectedEnvironment
from camera_audit_sidecar import profile_overrides
from verify_directed import check_pairs
class DirectedTests(unittest.TestCase):
    def test_six_physical_initial_conditions_do_not_mutate_source(self):
        source={'cases':[dict(id=s+'_center',road=13,road_kind=s,initial_offset_m=0,initial_yaw_deg=0,points=[{'s':0}]) for s in ('left','right')]};before=copy.deepcopy(source);c=directed_catalog(source)
        self.assertEqual(source,before);self.assertEqual(len(c['cases']),6)
        self.assertEqual([(x['initial_offset_m'],x['initial_yaw_deg']) for x in c['cases']],[(-.35,-2),(-.30,-2),(-.40,-2),(.35,2),(.30,2),(.40,2)])
        c['cases'][0]['points'][0]['s']=2;self.assertEqual(source,before)
    def test_no_seventh_reset_or_inference_mode_is_accepted(self):
        e=object.__new__(DirectedEnvironment);e.reset_count=6
        with self.assertRaises(ValueError):e.reset_route(1,'x','collect')
        e.reset_count=0
        with self.assertRaises(ValueError):e.reset_route(1,'x','infer')
    def test_baseline_camera_weather_profile_has_no_override(self):
        self.assertEqual(profile_overrides('baseline'),{'weather':{},'camera':{}})
    def test_algorithm_identity_excludes_location_but_detects_rule_change(self):
        a='def f(x):\n return x+1\n';b='\n\ndef f(x):\n return x+1\n';c='def f(x):\n return x+2\n'
        self.assertEqual(algorithm_ast(a,('f',)),algorithm_ast(b,('f',)));self.assertNotEqual(algorithm_ast(a,('f',)),algorithm_ast(c,('f',)))
    def pair_fixture(self):
        anchors=[dict(uid='old'+str(i),side='right',road='13',lane='-1',role='train',driver='learner',command='2',speed='2',desired_steer='-.1',episode='old',source_frame=str(3*i),tensor_sha256='old'+str(i)) for i in range(8)]
        selected=[dict(r,uid='new'+str(i),episode='learnerdirected:'+str(i%3+1),tensor_sha256='new'+str(i),collection_dataset='directed_learner') for i,r in enumerate(anchors)]
        return anchors,selected
    def test_full_certificate_rejects_two_episode_partial_and_bad_spacing(self):
        anchors,selected=self.pair_fixture();self.assertEqual(len(check_pairs(anchors,selected,{'speed':.25})['episodes']),3)
        for i,r in enumerate(selected):r['episode']='learnerdirected:'+str(i%2+1)
        with self.assertRaises(AssertionError):check_pairs(anchors,selected,{'speed':.25})
        anchors,selected=self.pair_fixture();selected[3]['source_frame']=selected[0]['source_frame']
        with self.assertRaises(AssertionError):check_pairs(anchors,selected,{'speed':.25})
    def test_full_certificate_rejects_target_sign_or_tolerance_change(self):
        anchors,selected=self.pair_fixture();selected[0]['desired_steer']='.1'
        with self.assertRaises(AssertionError):check_pairs(anchors,selected,{'speed':.25})
        anchors,selected=self.pair_fixture();selected[0]['speed']='2.26'
        with self.assertRaises(AssertionError):check_pairs(anchors,selected,{'speed':.25})
if __name__=='__main__':unittest.main()
