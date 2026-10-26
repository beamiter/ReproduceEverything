"""Pure launch-argument checks; no Docker daemon, pull or container execution."""
import unittest
import tempfile
import socket
from unittest.mock import Mock,patch
from types import SimpleNamespace
from runtime import container_command,OwnedCarlaServer,IMAGE,run_owned_command,check_loopback_port,docker_data_root


class RuntimeTests(unittest.TestCase):
    def test_disk_budget_uses_active_docker_data_root(self):
        with tempfile.TemporaryDirectory() as directory:
            server=OwnedCarlaServer('juliafun-carla-unit',25200,directory)
            with patch('runtime.checked',return_value='"/custom/docker data"') as query,patch('runtime.shutil.disk_usage',return_value=SimpleNamespace(free=0)) as usage:
                with self.assertRaisesRegex(RuntimeError,'40GiB'):
                    server.start(None)
            usage.assert_called_once_with('/custom/docker data')
            query.assert_called_once_with(['docker','info','--format','{{json .DockerRootDir}}'])

    def test_invalid_docker_data_root_is_rejected(self):
        for value in ('null','42','""','"relative/docker"'):
            with self.subTest(value=value),patch('runtime.checked',return_value=value):
                with self.assertRaises(ValueError):docker_data_root()

    def test_quality_is_explicit_and_bounded(self):
        self.assertIn("-quality-level=Epic",container_command("juliafun-carla-unit",25200,"token","Epic"))
        with self.assertRaises(ValueError):container_command("juliafun-carla-unit",25200,"token","arbitrary")

    def test_active_listener_is_not_taken_over(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            listener.bind(('127.0.0.1',0));listener.listen(1)
            with self.assertRaises(OSError):check_loopback_port(listener.getsockname()[1])

    def test_recently_closed_connection_does_not_block_next_stage(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            listener.bind(('127.0.0.1',0));listener.listen(1)
            port=listener.getsockname()[1]
            with socket.create_connection(('127.0.0.1',port),timeout=1) as peer:
                connection,_=listener.accept();connection.close()
                self.assertEqual(peer.recv(1),b'')
        check_loopback_port(port)

    def test_constrained_loopback_launch(self):
        argv=container_command('juliafun-carla-unit',25200,'unit-token')
        self.assertIn('--pull=never',argv)
        self.assertIn(IMAGE,argv)
        self.assertIn('127.0.0.1:25200:25200',argv)
        self.assertIn('127.0.0.1:25201:25201',argv)
        self.assertIn('--memory=24g',argv)
        self.assertIn('--cpus=8',argv)
        self.assertIn('org.juliafun.run=unit-token',argv)
        for forbidden in ['--privileged','--network=host','--net=host','-v','--volume']:
            self.assertNotIn(forbidden,argv)

    def test_rejects_unrelated_container_name(self):
        with self.assertRaises(ValueError):
            OwnedCarlaServer('other-project',25200,'unused')
        for port in (0,80,65535):
            with self.assertRaises(ValueError):
                OwnedCarlaServer('juliafun-carla-unit',port,'unused')

    def test_interrupted_client_is_terminated(self):
        child=Mock()
        child.wait.side_effect=[KeyboardInterrupt(),0]
        child.poll.return_value=None
        with patch('runtime.subprocess.Popen',return_value=child):
            with self.assertRaises(KeyboardInterrupt):
                run_owned_command(['owned-client'])
        child.terminate.assert_called_once()
        child.kill.assert_not_called()

    def test_completed_client_is_not_terminated(self):
        child=Mock()
        child.wait.return_value=0
        child.poll.return_value=0
        with patch('runtime.subprocess.Popen',return_value=child):
            self.assertEqual(run_owned_command(['owned-client']),0)
        child.terminate.assert_not_called()

    def test_uncertain_start_lookup_is_scoped_to_invocation(self):
        with tempfile.TemporaryDirectory() as directory:
            server=OwnedCarlaServer('juliafun-carla-unit',25200,directory)
            with patch('runtime.checked',return_value='a'*64) as query:
                server.recover_owned_id()
            self.assertEqual(server.cid,'a'*64)
            self.assertIn('label=org.juliafun.run='+server.token,query.call_args.args[0])

    def test_ambiguous_lookup_does_not_claim_a_container(self):
        with tempfile.TemporaryDirectory() as directory:
            server=OwnedCarlaServer('juliafun-carla-unit',25200,directory)
            with patch('runtime.checked',return_value='a'*64+'\n'+'b'*64):
                with self.assertRaises(RuntimeError):server.recover_owned_id()
            self.assertIsNone(server.cid)

    def test_auto_remove_race_is_confirmed_by_readback(self):
        with tempfile.TemporaryDirectory() as directory:
            server=OwnedCarlaServer('juliafun-carla-unit',25200,directory);server.cid='a'*64
            calls=[]
            def run(argv,**kwargs):
                calls.append(argv)
                return SimpleNamespace(returncode=1 if argv[1]=='inspect' else 0,stdout='',stderr='')
            with patch('runtime.subprocess.run',side_effect=run),patch('runtime.checked',side_effect=['a'*64,'']):
                server.close()
            self.assertIsNone(server.cid)
            self.assertFalse(any(argv[1]=='rm' for argv in calls))


if __name__=='__main__':unittest.main()
