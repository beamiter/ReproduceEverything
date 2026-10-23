import copy,unittest
from matched_metrics import metrics,parts,benefit_gate

class MatchedTests(unittest.TestCase):
    def row(self,target,pred):return dict(steer_target=target,steer_pred=pred,drive_target=.2,drive_pred=.2,episode='fixture',side='right',driver='learner',cte=.4,heading=0)
    def test_raw_and_obvious_signs_use_distinct_strict_margins(self):
        m=metrics([self.row(-.1,.049),self.row(-.1,.051),self.row(-.02,.2),self.row(-.1,0),self.row(-.1,-.11)])
        self.assertEqual(m['wrong_sign'],2);self.assertEqual(m['obvious_wrong_sign'],1);self.assertEqual(m['negative_targets'],4)
        self.assertEqual(metrics([self.row(-.1,.05)])['obvious_wrong_sign'],0)
    def test_parts_preserve_negative_recovery_and_source_slices(self):
        rows=[self.row(-.1,-.09),dict(self.row(.1,.09),side='left',driver='teacher')];p=parts(rows)
        self.assertEqual(p['right_learner_negative']['samples'],1);self.assertEqual(p['left_teacher_positive']['samples'],1);self.assertEqual(p['left_learner']['samples'],0);self.assertEqual(p['right_high_error']['samples'],1)
    def gate_fixture(self):
        result=dict(updates=800,images_exposed=51200,batchsize=64,initial_parameter_sha256='same',final_train={'strict_per_side_pass':True},final_development={'strict_per_side_pass':True})
        old={g:dict(samples=24,steer_mae=.003,steer_max=.01,wrong_sign=0,obvious_wrong_sign=0) for g in ['left','right','left_teacher','right_teacher','left_learner','right_learner','right_learner_negative']}
        new=copy.deepcopy(old);new['right_learner_negative']['steer_mae']=.002
        return [copy.deepcopy(result),copy.deepcopy(result)],{'old_two':{'development':old},'new_six':{'development':new}}
    def test_gate_rejects_teacher_regression_despite_primary_benefit(self):
        results,scores=self.gate_fixture();self.assertTrue(benefit_gate(results,scores,True)['passed'])
        for key,value in [('steer_mae',.004),('steer_max',.03),('wrong_sign',1),('obvious_wrong_sign',1)]:
            changed=copy.deepcopy(scores);changed['new_six']['development']['left_teacher'][key]=value
            self.assertFalse(benefit_gate(results,changed,True)['passed'],key)
    def test_gate_rejects_unpaired_or_incomplete_or_inaccurate_fit(self):
        results,scores=self.gate_fixture();self.assertFalse(benefit_gate(results,scores,False)['passed'])
        for broken in ['budget','init','absolute','primary']:
            r=copy.deepcopy(results);s=copy.deepcopy(scores)
            if broken=='budget':r[1]['updates']=799
            elif broken=='init':r[1]['initial_parameter_sha256']='different'
            elif broken=='absolute':r[1]['final_development']['strict_per_side_pass']=False
            else:s['new_six']['development']['right_learner_negative']['steer_mae']=.0029
            self.assertFalse(benefit_gate(r,s,True)['passed'],broken)
if __name__=='__main__':unittest.main()
