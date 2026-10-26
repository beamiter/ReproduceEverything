import copy,json,pathlib,tempfile,unittest,subprocess,sys
from unittest.mock import patch
from baseline import baseline_config,trusted_checkpoint,CONFIG,REPO,freeze
from baseline_sidecar import BaselinePolicyEnvironment
from weather_contract import validate_weather_contract

class BaselineTests(unittest.TestCase):
    def test_optimized_python_still_enforces_evaluation_contract(self):
        # Run the real guard under -O, where assert statements disappear.
        with tempfile.TemporaryDirectory() as t:
            root=pathlib.Path(t)
            (root/'replay').mkdir()
            (root/'replay/proof.toml').write_text('')
            (root/'catalog.json').write_text('{}')
            (root/'contract.json').write_text(json.dumps({'max_resets':2}))
            valid={'counts':{'resets':2,'ready':2},'main_teacher_actions':0,'heldout':0,'all_native_checks_passed':True,'accepted':True}
            violations=[('resets',1),('ready',3),('main_teacher_actions',1),('heldout',1),('all_native_checks_passed',False),('resets',2.0),('ready',True),('main_teacher_actions',False),('heldout',False),('accepted','false'),('all_native_checks_passed',1),('ready',-1),('resets','2'),('max_resets',True),('max_resets',2.0),('max_resets',-1)]
            script="import pathlib,sys;from baseline import assess;\ntry: assess(pathlib.Path(sys.argv[1]))\nexcept ValueError as e: print(e);sys.exit(0)\nsys.exit(2)"
            for field,value in violations:
                with self.subTest(field=field):
                    evidence=copy.deepcopy(valid)
                    contract={'max_resets':2}
                    if field=='max_resets':contract[field]=value
                    else:(evidence['counts'] if field in ('resets','ready') else evidence)[field]=value
                    (root/'contract.json').write_text(json.dumps(contract))
                    (root/'native-analysis.json').write_text(json.dumps(evidence))
                    result=subprocess.run([sys.executable,'-O','-c',script,str(root)],cwd=CONFIG.parent,text=True,capture_output=True)
                    self.assertEqual(result.returncode,0,result.stderr)
                    self.assertIn('baseline',result.stdout)
                    self.assertFalse((root/'baseline-result.json').exists())

    def test_optimized_python_rejects_unrecognized_baseline(self):
        with tempfile.TemporaryDirectory() as t:
            config=pathlib.Path(t)/'config.json';config.write_text(json.dumps({'id':'untrusted'}))
            script="import pathlib,sys,baseline;baseline.CONFIG=pathlib.Path(sys.argv[1]);\ntry: baseline.baseline_config()\nexcept ValueError: sys.exit(0)\nsys.exit(2)"
            result=subprocess.run([sys.executable,'-O','-c',script,str(config)],cwd=CONFIG.parent,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_only_verified_model_and_explicit_profile_sizes(self):
        c=baseline_config();self.assertEqual(c['checkpoint_sha256'],'00727d52ee032069dbddca0a395981e766776b732387dc08cfc8059fa87a2113');self.assertEqual({k:len(v) for k,v in c['profiles'].items()},{'demo':2,'regression':4,'evaluate':12})
        self.assertEqual({e['side'] for e in c['profiles']['demo']},{'left','right'});self.assertEqual(len(validate_weather_contract(c['weather_contract'])['values']),14)
        self.assertTrue(all(e['mode']=='normal' for es in c['profiles'].values() for e in es))
    def test_explicit_runtime_is_not_silently_replaced(self):
        from baseline import find_julia
        with self.assertRaises(FileNotFoundError):find_julia('/tmp/juliafun-no-such-explicit-julia')
        with patch.dict('os.environ',{'JULIA':'/tmp/juliafun-no-such-env-julia'}):
            with self.assertRaises(FileNotFoundError):find_julia()
    def test_missing_and_changed_weights_fail_before_deserialization(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/'candidate.jls'
            with self.assertRaises(FileNotFoundError):trusted_checkpoint(p,baseline_config())
            p.write_bytes(b'not a trusted checkpoint')
            with self.assertRaises(ValueError):trusted_checkpoint(p,baseline_config())
    def test_scope_and_inference_only_boundary(self):
        for m in ({},{'purpose':'verified_baseline','baseline_max_resets':3}):
            with self.assertRaises(ValueError):BaselinePolicyEnvironment(None,None,m,None)
        e=object.__new__(BaselinePolicyEnvironment)
        with self.assertRaises(ValueError):e.teacher_info()
    def test_environment_is_pinned_without_absolute_local_model_or_sidecar(self):
        text=CONFIG.read_text();self.assertNotIn('/home/',text);self.assertFalse(pathlib.Path(baseline_config()['checkpoint_relative']).is_absolute());self.assertTrue((REPO/'e2e/Manifest-v1.12.toml').is_file())

class BaselineDemoOrchestrationTests(unittest.TestCase):
    def test_one_command_demo_exports_local_video_after_real_run_assessment(self):
        import baseline
        with tempfile.TemporaryDirectory() as t:
            output=pathlib.Path(t)/'new-run'
            argv=['baseline.py','--output',str(output)]
            with patch('sys.argv',argv),patch.object(baseline,'find_julia',return_value='/existing/julia'),patch.object(baseline,'preflight',return_value={'video_tools':{'ffmpeg':'ffmpeg','ffprobe':'ffprobe'}}),patch.object(baseline,'freeze'),patch.object(baseline,'run') as native,patch.object(baseline,'assess',return_value=True),patch.object(baseline,'local_demo_videos') as media:
                self.assertEqual(baseline.main(),0);native.assert_called_once();media.assert_called_once_with(output)
    def test_missing_media_does_not_start_a_simulator(self):
        import baseline
        with tempfile.TemporaryDirectory() as t:
            with patch('sys.argv',['baseline.py','--output',str(pathlib.Path(t)/'new-run')]),patch.object(baseline,'find_julia',return_value='/existing/julia'),patch.object(baseline,'preflight',return_value={'video_tools':{'ffmpeg':None,'ffprobe':None}}),patch.object(baseline,'run') as native:
                with self.assertRaises(RuntimeError):baseline.main()
                native.assert_not_called()

if __name__=='__main__':unittest.main()
