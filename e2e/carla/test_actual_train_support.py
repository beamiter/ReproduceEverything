import unittest,pathlib
from actual_train_support import unique_cache_index,verify_loader_row

class ActualTrainSupportTests(unittest.TestCase):
    def cache(self):return [dict(group='TRAIN',reference='original12|fresh',input_sha256=str(i)) for i in range(512)]
    def source(self):
        data=pathlib.Path('/tmp/dataset');f=dict(file='frame.rgb',episode='1',source_frame='10',target_frame='11',speed='3');c=dict(f,driver='teacher',desired_steer='.1',desired_throttle='.2',desired_brake='0');r=dict(role='train',source_dataset=str(data),file=str(data/'frame.rgb'),source_frame='10',target_frame='11',speed='3',driver='teacher',desired_steer='.1',desired_drive='.2');return r,(data,f,c,dict(split='train',map='Town01'))
    def test_all512_unique_actual_optimizer_inputs_have_cache_identity(self):self.assertEqual(len(unique_cache_index(self.cache())),512)
    def test_partial_or_duplicated_cache_cannot_be_substituted_for_full_pool(self):
        with self.assertRaises(ValueError):unique_cache_index(self.cache()[:-1])
        with self.assertRaises(ValueError):unique_cache_index(self.cache()+[self.cache()[0]])
    def test_shifted_loader_row_or_control_linkage_is_rejected(self):
        r,s=self.source();verify_loader_row(r,s);r['source_frame']='9'
        with self.assertRaises(ValueError):verify_loader_row(r,s)
        r,s=self.source();s[2]['episode']='2'
        with self.assertRaises(ValueError):verify_loader_row(r,s)
    def test_diagnostic_source_cannot_masquerade_as_actual_train(self):
        r,s=self.source();s[3]['split']='diagnostic'
        with self.assertRaises(ValueError):verify_loader_row(r,s)

if __name__=='__main__':unittest.main()
