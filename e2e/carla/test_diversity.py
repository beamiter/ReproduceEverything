import copy,unittest
from diversity_experiment import budget_check,benefit_gate,build_catalog,MAX_NEW,FREE_FLOOR
from freeze_diversity import match_recovery

class DiversityTests(unittest.TestCase):
    def test_budget_boundaries_fail_closed(self):
        budget_check(MAX_NEW,FREE_FLOOR)
        with self.assertRaises(RuntimeError):budget_check(MAX_NEW+1,FREE_FLOOR)
        with self.assertRaises(RuntimeError):budget_check(0,FREE_FLOOR-1)
    def test_resets_are_full_cases_and_catalog_is_not_mutated(self):
        source={'cases':[dict(id=side+'_center',road=13,road_kind=side,initial_offset_m=0,initial_yaw_deg=0,points=[{'s':0}]) for side in ('left','right')]}
        before=copy.deepcopy(source);catalog=build_catalog(source)
        self.assertEqual(source,before);self.assertEqual(len(catalog['cases']),12)
        for side in ('left','right'):
            cases=[c for c in catalog['cases'] if c['road_kind']==side]
            self.assertEqual(len({(c['initial_offset_m'],c['initial_yaw_deg']) for c in cases}),6)
        catalog['cases'][0]['points'][0]['s']=8;self.assertEqual(source,before)
    def test_matching_preserves_episode_quotas_and_frame_gaps(self):
        targets=[dict(index=i,speed=2,cte=.1,heading=.01,progress=3) for i in range(8)]
        candidates=[dict(index=ep*100+f,episode='new:'+str(ep),source_frame=f,tensor_sha256=str(ep)+'/'+str(f),speed=2,cte=.1,heading=.01,progress=3) for ep in range(1,7) for f in range(8)]
        selected,pairs=match_recovery(targets,candidates)
        self.assertEqual(len({x['tensor_sha256'] for x in selected}),8)
        self.assertEqual([sum(x['episode']=='new:'+str(ep) for x in selected) for ep in range(1,7)],[2,2,1,1,1,1])
        self.assertEqual([p['normalized_distance'] for p in pairs],[0]*8)
        for ep in (1,2):
            frames=[x['source_frame'] for x in selected if x['episode']=='new:'+str(ep)];self.assertGreaterEqual(abs(frames[1]-frames[0]),3)
    def test_missing_reset_or_adjacent_only_never_substituted(self):
        targets=[dict(index=i,speed=2,cte=0,heading=0,progress=0) for i in range(8)]
        candidates=[dict(index=ep,episode='new:'+str(ep),source_frame=0,tensor_sha256=str(ep),speed=2,cte=0,heading=0,progress=0) for ep in range(6)]
        with self.assertRaises(ValueError):match_recovery(targets,candidates[:-1])
        with self.assertRaises(ValueError):match_recovery(targets,candidates)
    def test_gate_requires_sidewise_benefit_sign_safety_and_exact_budget(self):
        part={s:{'steer_mae':.003,'wrong_sign':0} for s in ('left','right')}
        part.update({s+'_learner':{'steer_mae':.003} for s in ('left','right')})
        old=dict(updates=800,images_exposed=51200,initial_parameter_sha256='same',final_train={'strict_per_side_pass':True},final_development={'strict_per_side_pass':True,'parts':part})
        new=copy.deepcopy(old)
        for s in ('left','right'):new['final_development']['parts'][s+'_learner']['steer_mae']=.002
        self.assertTrue(benefit_gate([old,new]))
        for broken in ('sign','budget','strict','initial','right'):
            b=copy.deepcopy(new)
            if broken=='sign':b['final_development']['parts']['left']['wrong_sign']=1
            elif broken=='budget':b['updates']=799
            elif broken=='strict':b['final_train']['strict_per_side_pass']=False
            elif broken=='initial':b['initial_parameter_sha256']='other'
            else:b['final_development']['parts']['right_learner']['steer_mae']=.0029
            self.assertFalse(benefit_gate([old,b]),broken)
if __name__=='__main__':unittest.main()
