"""Own a disposable server; never attach the experiment to an existing server."""
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


def validate_port(port):
    if type(port) is not int or not 2100 <= port <= 2190:
        raise ValueError('experiments require a new private port in 2100..2190, never 2000')


class PrivateServer:
    def __init__(self, carla_root, output, port=2100, startup_timeout=300,ros2=False):
        validate_port(port)
        self.root = Path(carla_root).resolve()
        self.output = Path(output).resolve()
        self.port = port
        self.startup_timeout = startup_timeout
        self.process = None
        self.log = None
        self.ros2=ros2
        if ros2:
            host_namespace=os.environ.get('TRAILER_HOST_NETNS')
            if not host_namespace or host_namespace==os.readlink('/proc/self/ns/net'):
                raise ValueError('private ROS 2 needs an isolated network namespace; use run_ros2_validation.sh')

    def __enter__(self):
        script = self.root/'CarlaUE4.sh'
        if not script.is_file():
            raise FileNotFoundError(script)
        # Exclusive output creation also prevents overwriting old experimental evidence.
        self.output.mkdir(parents=True, exist_ok=False)
        for port in (self.port, self.port+1, self.port+2):
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                sock.bind(('0.0.0.0', port))
        self.log = (self.output/'server.log').open('w')
        # A small map reduces startup cost. NullRHI crashes this packaged build;
        # use the normal offscreen renderer and disable rendering after connection.
        args = [str(script), '/Game/Carla/Maps/Town01', '-RenderOffScreen',
                '-nosound', '-stdout', '-FullStdOutLogOutput',
                f'-carla-rpc-port={self.port}']
        if self.ros2:args.append('--ros2')
        try:
            self.process = subprocess.Popen(args, cwd=self.root, stdout=self.log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
            (self.output/'server_lease.json').write_text(json.dumps({
                'pid': self.process.pid, 'port': self.port, 'command': args,
                'started_unix_s': time.time(), 'owns_private_server': True}, indent=2))
            return self
        except BaseException:
            self.close()
            raise

    def connect(self, carla):
        # The only client constructor in the runner is bound to our newly started process.
        deadline = time.monotonic()+self.startup_timeout
        last_report = 0
        last_error = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError('private CARLA exited; inspect server.log')
            try:
                stage = 'TCP readiness'
                with socket.create_connection(('127.0.0.1',self.port),timeout=.3):
                    pass
                # Recreate after failures: a client constructed before the server
                # was ready kept timing out, while a fresh client reached it.
                client = carla.Client('127.0.0.1', self.port, 1)
                client.set_timeout(5.0)
                stage = 'get_server_version'
                version = client.get_server_version()
                if version.split('-')[0] != '0.9.16':
                    raise ValueError(f'expected 0.9.16, got {version}')
                stage = 'get_world'
                world = client.get_world()
                stage = 'get_actors'
                if world.get_actors().filter('vehicle.*'):
                    raise ValueError('private world unexpectedly contains vehicles')
                client.set_timeout(15.0)
                return client, world
            except (RuntimeError,OSError) as error:
                last_error = stage+': '+str(error)
                if time.monotonic()-last_report>10:
                    print('waiting for private server:',last_error,flush=True)
                    last_report = time.monotonic()
                time.sleep(.5)
        raise TimeoutError('private CARLA startup timed out: '+str(last_error))

    def close(self):
        if self.process is not None:
            # Only this instance's new process group is signalled; no pkill/name matching.
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline=time.monotonic()+10
            while time.monotonic()<deadline:
                self.process.poll()
                try:
                    os.killpg(self.process.pid,0)
                except ProcessLookupError:
                    break
                time.sleep(.1)
            else:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.process.wait(timeout=5)
            (self.output/'server_closed.json').write_text(json.dumps({
                'pid':self.process.pid,'returncode':self.process.returncode,
                'closed_unix_s':time.time(),'only_owned_process_group_signalled':True},indent=2))
        if self.log:
            self.log.close()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def set_step(world, dt):
    if not 0 < dt <= .1:
        raise ValueError('private experiment dt must be in (0, 0.1]')
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = dt
    settings.substepping = True
    settings.max_substep_delta_time = .01
    settings.max_substeps = 16
    settings.no_rendering_mode = True
    world.apply_settings(settings)
    world.tick()
    actual=world.get_settings()
    if (not actual.synchronous_mode or actual.max_substeps!=16
            or not math.isclose(actual.fixed_delta_seconds,dt,abs_tol=1e-7)
            or not math.isclose(actual.max_substep_delta_time,.01,abs_tol=1e-7)):
        raise RuntimeError('private timestep/substep settings did not read back')
