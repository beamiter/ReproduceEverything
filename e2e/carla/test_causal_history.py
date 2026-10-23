import unittest
from causal_history_data import causal_ids
class CausalHistoryTests(unittest.TestCase):
    def frames(self):return {i:dict(image_timestamp=(i-10)*.05) for i in range(10,20)}
    def test_reset_padding_and_chronology(self):
        self.assertEqual(causal_ids(10,10,self.frames()),[10,10,10]);self.assertEqual(causal_ids(10,11,self.frames()),[10,10,11]);self.assertEqual(causal_ids(10,15,self.frames()),[13,14,15])
    def test_missing_is_not_interpolated_or_borrowed(self):
        a=self.frames();del a[14]
        with self.assertRaises(ValueError):causal_ids(10,15,a)
        with self.assertRaises(ValueError):causal_ids(10,9,a)
    def test_native_timestamps_not_only_ids(self):
        a=self.frames();a[14]['image_timestamp']+=.03
        with self.assertRaises(ValueError):causal_ids(10,15,a)

class HistoryGateTests(unittest.TestCase):
    def parts(self,mae=.03,maximum=.10,drive=.01,wrong=0):return dict(parts={s:dict(steer_mae=mae,steer_max=maximum,drive_mae=drive,obvious_wrong_sign=wrong) for s in ('left','right')})
    def test_each_side_relative_and_absolute_gate(self):
        from analyze_causal_history import gate
        c=self.parts(.05);h=self.parts(.03);self.assertTrue(gate(c,h)[0]);h['parts']['right']['steer_mae']=.049;self.assertFalse(gate(c,h)[0])
    def test_no_average_hides_drive_wrong_sign_or_maximum(self):
        from analyze_causal_history import gate
        c=self.parts(.05)
        for field,value in [('drive_mae',.04),('obvious_wrong_sign',1),('steer_max',.151)]:
            h=self.parts(.03);h['parts']['left'][field]=value;self.assertFalse(gate(c,h)[0])

if __name__=='__main__':unittest.main()
