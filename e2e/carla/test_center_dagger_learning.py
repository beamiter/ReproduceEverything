import unittest,collections
from center_dagger_learning import paired_slots

class DaggerLearningTests(unittest.TestCase):
    def pools(self):
        teacher=[dict(side=s,episode=s+str(ep),source_frame=str(i),tensor_sha256='t'+s+str(ep)+':'+str(i)) for s in ('left','right') for ep,n in enumerate((86,85,85)) for i in range(n)]
        learner=[dict(side=s,episode='new'+s+str(ep),source_frame=str(i),tensor_sha256='n'+s+str(ep)+':'+str(i)) for s in ('left','right') for ep in range(3) for i in range(24)]
        return teacher,learner
    def test_slot_composition_and_repeatability(self):
        teacher,learner=self.pools();a,b=paired_slots(teacher,learner);self.assertEqual((a,b),paired_slots(teacher,learner));self.assertEqual(len(a),512);self.assertEqual(len(b),512)
        self.assertEqual(sum(x==y for x,y in zip(a,b)),384)
        self.assertEqual(collections.Counter(r['side'] for r in b),dict(left=256,right=256));self.assertEqual(sum(r['tensor_sha256'].startswith('n') for r in b),128)
    def test_no_repeated_frames_to_meet_quota(self):
        teacher,learner=self.pools()
        with self.assertRaises(ValueError):paired_slots(teacher,learner[:12])
        with self.assertRaises(ValueError):paired_slots(teacher,[dict(r,tensor_sha256='duplicate') for r in learner])

if __name__=='__main__':unittest.main()
