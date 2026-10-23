import hashlib,json,pathlib,tempfile,unittest
from unittest.mock import patch
from unseen_road_experiment import make_catalog,freeze_policy
from study_policy_sidecar import StudyPolicyEnvironment
from ready_policy_sidecar import ReadyPolicyEnvironment

class UnseenRoadTests(unittest.TestCase):
    def test_catalog_has_four_explicit_directions_without_training_road(self):
        points=[dict(x=i*.5,y=0.,z=0.,yaw=0.,s=i*.5,road=12,lane=-1) for i in range(81)];roads=[]
        for road,lane,kind in ((14,-1,'right'),(14,1,'left'),(12,-1,'straight'),(12,1,'straight')):
            ps=[dict(p,road=road,lane=lane) for p in points];roads.append(dict(road=road,lane=lane,kind=kind,points=ps,extended_points=ps,length=40.,total_turn_deg=0.,max_curvature=0.,tail_roads=[]))
        c=make_catalog(dict(roads=roads),dict(cases=[],evaluation={}))
        self.assertEqual(len(c['cases']),4);self.assertEqual({x['side'] for x in c['cases']},{'left','right','straight'});self.assertEqual({p['road'] for x in c['cases'] for p in x['points']},{12,14});self.assertTrue(all(x['command']==2 for x in c['cases']))
    def test_teacher_failure_cannot_release_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=pathlib.Path(tmp);p=r/'protocol.json';p.write_text('{}');(r/'protocol.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest());(r/'teacher').mkdir();(r/'teacher/analysis.json').write_text('{"accepted":false}')
            with self.assertRaises(ValueError):freeze_policy(r)
            self.assertFalse((r/'policy').exists())
    def test_eight_policy_resets_need_explicit_allocation(self):
        with patch.object(ReadyPolicyEnvironment,'__init__',return_value=None):
            self.assertEqual(StudyPolicyEnvironment(None,None,dict(study_max_resets=8),'/tmp').MAX_RESETS,8)
            with self.assertRaises(ValueError):StudyPolicyEnvironment(None,None,dict(study_max_resets=7),'/tmp')

if __name__=='__main__':unittest.main()
