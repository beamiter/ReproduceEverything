import json,pathlib,tempfile,unittest
from export_ready_videos import sequence

class ReadyVideoTests(unittest.TestCase):
    def test_actual_feedback_sequence_includes_ready_and_all_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp);(p/'ready.json').write_text(json.dumps(dict(final=dict(frame=10))));(p/'frames.jsonl').write_text('\n'.join(json.dumps(dict(frame=i)) for i in range(10,13)))
            trace=[dict(source_frame=str(i),target_frame=str(i+1)) for i in (10,11)]
            self.assertEqual([r['frame'] for r in sequence(p,trace)],[10,11,12])
            with self.assertRaises(ValueError):sequence(p,[dict(source_frame='11',target_frame='12')])
            with self.assertRaises(ValueError):sequence(p,[dict(source_frame='10',target_frame='12')])

if __name__=='__main__':unittest.main()
