import json, pathlib, sys, tempfile, threading, unittest
from unittest import mock
import experiment_status as status

A='a'*40
B='b'*40


class AtomicStatusTests(unittest.TestCase):
    def test_invalid_json_keeps_previous_document(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'s.json';status.atomic_json(p,{'old':1})
            with self.assertRaises(ValueError):status.atomic_json(p,{'bad':float('nan')})
            self.assertEqual(json.loads(p.read_text()),{'old':1})

    def test_replace_failure_keeps_old_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'s.json';status.atomic_json(p,{'old':1})
            with mock.patch.object(status.os,'replace',side_effect=OSError('injected')):
                with self.assertRaises(OSError):status.atomic_json(p,{'new':2})
            self.assertEqual(json.loads(p.read_text()),{'old':1});self.assertEqual(list(pathlib.Path(d).iterdir()),[p])

    def test_reader_never_sees_partial_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'s.json';status.atomic_json(p,{'n':0,'body':'x'*2000});stop=threading.Event();errors=[]
            def read():
                while not stop.is_set():
                    try:json.loads(p.read_text())
                    except Exception as e:errors.append(e)
            thread=threading.Thread(target=read);thread.start()
            try:
                for i in range(12):status.atomic_json(p,{'n':i,'body':'x'*2000})
            finally:stop.set();thread.join(timeout=2)
            self.assertFalse(errors);self.assertFalse(thread.is_alive())


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.tmp.name)/'run'
        self.git=mock.patch.object(status,'git_state',return_value=(A,False));self.git.start()
        self.state=status.ExperimentStatus(self.root,self.tmp.name)

    def tearDown(self):self.git.stop();self.tmp.cleanup()
    def read(self):return json.loads(self.state.path.read_text())
    def consistent(self):
        a=self.read();self.assertEqual(a,json.loads(self.state.progress.read_text()));self.assertEqual(a,json.loads(self.state.result.read_text()));return a

    def test_gate_failure_is_terminal_completion_not_running(self):
        with self.state.execution():self.state.complete('gate_failed',{'accepted':False})
        a=self.consistent();self.assertEqual(a['status'],'completed');self.assertEqual(a['outcome'],'gate_failed')
        self.assertTrue(a['terminal']);self.assertFalse(a['running']);self.assertEqual(a['stage'],'completed');self.assertIsNotNone(a['finished_at'])
        self.assertEqual(a['current_sha'],A);self.assertFalse(self.state.lock.exists())

    def test_validation_failure_reaches_both_terminal_snapshots(self):
        with self.assertRaisesRegex(ValueError,'bad contract'):
            with self.state.execution():self.state.phase('verify');raise ValueError('bad contract')
        a=self.consistent();self.assertEqual(a['status'],'failed');self.assertEqual(a['failed_phase'],'verify');self.assertFalse(a['running'])

    def test_keyboard_interrupt_is_terminal_and_unlocks(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.state.execution():raise KeyboardInterrupt()
        self.assertEqual(self.consistent()['status'],'interrupted');self.assertFalse(self.state.lock.exists())

    def test_missing_completion_is_failure(self):
        with self.assertRaisesRegex(RuntimeError,'without terminal'):
            with self.state.execution():pass
        self.assertEqual(self.consistent()['status'],'failed')

    def test_duplicate_or_terminal_start_does_not_overwrite_owner(self):
        with self.state.execution():
            original=self.read()
            with self.assertRaises(ValueError):status.ExperimentStatus(self.root,self.tmp.name).begin()
            self.assertEqual(original,self.read());self.state.complete('done')
        final=self.read()
        with self.assertRaises(ValueError):status.ExperimentStatus(self.root,self.tmp.name).begin()
        self.assertEqual(final,self.read())

    def test_commit_finalization_updates_both_sha_aliases(self):
        with self.state.execution():self.state.complete('done')
        with mock.patch.object(status,'git_state',return_value=(B,True)):self.state.finalize_commit()
        a=self.consistent();self.assertEqual(a['source_sha'],A);self.assertEqual(a['commit_sha'],B);self.assertEqual(a['current_sha'],B);self.assertTrue(a['worktree_clean'])

    def test_dirty_commit_cannot_finalize(self):
        with self.state.execution():self.state.complete('done')
        before=self.read()
        with self.assertRaises(ValueError):self.state.finalize_commit()
        self.assertEqual(before,self.read())

    def test_active_run_cannot_finalize(self):
        with self.state.execution():
            with self.assertRaises(ValueError):self.state.finalize_commit()
            self.state.complete('done')

    def test_terminal_run_cannot_transition_back(self):
        with self.state.execution():self.state.complete('done')
        with self.assertRaises(ValueError):self.state.phase('training')
        with self.assertRaises(ValueError):self.state.fail(RuntimeError('late'))
        self.assertEqual(self.read()['status'],'completed')

    def test_canonical_terminal_survives_mirror_interruption_and_repairs(self):
        real=status.atomic_json
        def injected(path,value):
            if pathlib.Path(path)==self.state.result and value.get('terminal'):raise OSError('mirror failed')
            real(path,value)
        with self.assertRaises(OSError):
            with self.state.execution():
                with mock.patch.object(status,'atomic_json',side_effect=injected):self.state.complete('done')
        self.assertEqual(self.read()['status'],'completed')
        self.assertEqual(json.loads(self.state.result.read_text())['status'],'running')
        loaded=status.ExperimentStatus.load(self.root,self.tmp.name);loaded.repair_mirrors();self.consistent()

    def test_initial_mirror_failure_leaves_failed_canonical_not_active(self):
        real=status.atomic_json
        def injected(path,value):
            if pathlib.Path(path)==self.state.result:raise OSError('mirror failed')
            real(path,value)
        with mock.patch.object(status,'atomic_json',side_effect=injected):
            with self.assertRaises(OSError):self.state.begin()
        self.assertEqual(self.read()['status'],'failed');self.assertFalse(self.state.lock.exists())
        self.assertEqual(self.read()['error'],{'type':'OSError','message':'mirror failed'})

    def test_custom_top_level_mirrors_share_snapshot(self):
        p=pathlib.Path(self.tmp.name)/'PROGRESS.json';r=pathlib.Path(self.tmp.name)/'RESULT.json'
        s=status.ExperimentStatus(self.root,self.tmp.name,p,r)
        with s.execution():s.complete('done')
        self.assertEqual(json.loads(p.read_text()),json.loads(r.read_text()))

    def test_mirror_paths_must_be_distinct(self):
        with self.assertRaises(ValueError):status.ExperimentStatus(self.root,self.tmp.name,self.root/'run-status.json')

    def test_failed_subprocess_is_terminal(self):
        with self.assertRaisesRegex(RuntimeError,'exited 7'):
            self.state.run_command([sys.executable,'-c','raise SystemExit(7)'],max_seconds=2,poll_seconds=.01)
        self.assertEqual(self.consistent()['status'],'failed')

    def test_spawn_failure_is_terminal(self):
        with mock.patch.object(status.subprocess,'Popen',side_effect=OSError('cannot spawn')):
            with self.assertRaises(OSError):self.state.run_command(['unused'])
        self.assertEqual(self.consistent()['error']['type'],'OSError')

    def test_successful_child_missing_analysis_does_not_remain_running(self):
        with self.assertRaises(FileNotFoundError):
            self.state.run_command([sys.executable,'-c','pass'],max_seconds=2,analysis_name='offline-analysis.json',poll_seconds=.01)
        a=self.consistent();self.assertEqual(a['status'],'failed');self.assertEqual(a['failed_phase'],'analysis')

    def test_successful_child_gate_failure_is_completed(self):
        code='import pathlib,json,sys;pathlib.Path(sys.argv[1]).write_text(json.dumps({"accepted":False}))'
        self.state.run_command([sys.executable,'-c',code,str(self.root/'offline-analysis.json')],max_seconds=2,analysis_name='offline-analysis.json',poll_seconds=.01)
        self.assertEqual(self.consistent()['outcome'],'gate_failed');self.assertFalse(self.read()['summary']['accepted'])

    def test_timeout_terminates_owned_child_and_finalizes(self):
        with self.assertRaises(TimeoutError):self.state.run_command([sys.executable,'-c','import time;time.sleep(5)'],max_seconds=.02,poll_seconds=.01)
        self.assertEqual(self.consistent()['error']['type'],'TimeoutError');self.assertFalse(self.state.lock.exists())

    def test_existing_fit_never_starts_a_second_child(self):
        (self.root/'fits').mkdir(parents=True)
        with mock.patch.object(status.subprocess,'Popen') as child:
            with self.assertRaises(ValueError):self.state.run_command(['unused'])
            child.assert_not_called()
        self.assertFalse(self.state.path.exists())

    def test_nonfinite_or_nonpositive_deadline_never_starts_child(self):
        with mock.patch.object(status.subprocess,'Popen') as child:
            for value in (float('nan'),float('inf'),0.,-1.):
                with self.subTest(value=value):
                    with self.assertRaises(ValueError):self.state.run_command(['unused'],max_seconds=value)
            child.assert_not_called()
        self.assertFalse(self.state.path.exists())


class LegacyTerminalTests(unittest.TestCase):
    def pair(self,d,progress,result):
        p=pathlib.Path(d)/'P.json';r=pathlib.Path(d)/'R.json';status.atomic_json(p,progress);status.atomic_json(r,result);return p,r

    def test_stale_sha_is_repaired_without_metric_changes(self):
        with tempfile.TemporaryDirectory() as d:
            p,r=self.pair(d,dict(stage='completed',commit_sha=B,current_sha=A),dict(status='completed_gate_failed',commit_sha=B,MAE=.2))
            pair=status.normalize_legacy_pair(p,r,pathlib.Path(d)/'backup')
            self.assertEqual(pair[0]['current_sha'],B);self.assertEqual(pair[1]['current_sha'],B);self.assertEqual(pair[0]['execution_source_sha'],A)
            self.assertEqual(pair[1]['MAE'],.2);self.assertEqual(pair[0]['status_revision'],pair[1]['status_revision'])
            self.assertEqual(json.loads((pathlib.Path(d)/'backup/P.json').read_text())['current_sha'],A)

    def test_mismatched_or_active_legacy_pair_is_not_rewritten(self):
        for progress in [dict(stage='running',commit_sha=B),dict(stage='completed',commit_sha=A)]:
            with self.subTest(progress=progress),tempfile.TemporaryDirectory() as d:
                p,r=self.pair(d,progress,dict(status='completed',commit_sha=B));before=p.read_bytes(),r.read_bytes()
                with self.assertRaises(ValueError):status.normalize_legacy_pair(p,r,pathlib.Path(d)/'backup')
                self.assertEqual(before,(p.read_bytes(),r.read_bytes()))


if __name__=='__main__':unittest.main()
