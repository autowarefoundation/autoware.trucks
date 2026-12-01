from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as N
from unittest.mock import Mock,patch
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from native_coupling.private_server import PrivateServer


class PrivateServerTests(unittest.TestCase):
    def test_failed_client_is_recreated_after_server_readiness(self):
        first=N(set_timeout=lambda _:None,get_server_version=Mock(side_effect=RuntimeError('early client failed')))
        world=N(get_actors=lambda:N(filter=lambda _:[]))
        second=N(set_timeout=lambda _:None,get_server_version=lambda:'0.9.16',get_world=lambda:world)
        carla=N(Client=Mock(side_effect=[first,second]))
        server=PrivateServer('.', '/tmp/not-used-in-connect-test',2100)
        server.process=N(poll=lambda:None)
        with patch('native_coupling.private_server.socket.create_connection',return_value=nullcontext()),patch('native_coupling.private_server.time.sleep'):
            client,actual=server.connect(carla)
        self.assertIs(client,second);self.assertIs(actual,world)
        self.assertEqual(carla.Client.call_count,2)
        self.assertEqual(carla.Client.call_args.args,('127.0.0.1',2100,1))

    def test_occupied_port_never_starts_or_attaches_to_existing_server(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);(root/'CarlaUE4.sh').write_text('test fixture, never executed')
            server=PrivateServer(root,root/'out',2100)
            sock=Mock();sock.__enter__=Mock(return_value=sock);sock.__exit__=Mock(return_value=False)
            sock.bind.side_effect=OSError('port occupied')
            with patch('native_coupling.private_server.socket.socket',return_value=sock),patch('native_coupling.private_server.subprocess.Popen') as start:
                with self.assertRaises(OSError):server.__enter__()
                start.assert_not_called()

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);(root/'CarlaUE4.sh').write_text('test fixture, never executed')
            out=root/'out';out.mkdir();(out/'evidence').write_text('keep')
            server=PrivateServer(root,out,2100)
            with patch('native_coupling.private_server.subprocess.Popen') as start:
                with self.assertRaises(FileExistsError):server.__enter__()
                start.assert_not_called()
            self.assertEqual((out/'evidence').read_text(),'keep')


if __name__=='__main__':unittest.main()
