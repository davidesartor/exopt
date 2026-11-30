"""The Pi over ssh, in-process: saved connections, forwarded ports, its copy of exopt; or simulated legs here."""

from pathlib import Path
import importlib.util
import io
import json
import re
import shlex
import signal
import socket
import socketserver
import subprocess
import sys
import tarfile
import threading

import paramiko

USER = "pi"
CHECKOUT = "exo_files/exopt"  # the Pi's copy of exopt, from its home folder
SETTINGS_FILE = Path.home() / ".config" / "exopt" / "pi.json"
KEPT = 20000  # characters of a command's output kept
REPO = Path(__file__).resolve().parents[2]
COPIED = ("src", "pyproject.toml", "uv.lock")  # what the Pi runs: this computer's files as they are, committed or not
MOCK = "mock"  # a connection's address for simulated legs on this computer


def load_connections() -> list[dict]:
    """This computer's saved ways to the Pi, one per network or device: [{name, address, password}]."""
    try:
        return json.loads(SETTINGS_FILE.read_text())["connections"]
    except (OSError, ValueError, KeyError):
        return []


def connect(connection: dict, ports: tuple[int, ...]) -> "Tunnel | Local":
    """The Pi at a saved connection, or this computer standing in for it when the address is `mock`."""
    return Local(ports) if connection["address"].strip().lower() == MOCK else Tunnel(connection, ports)


def ports_taken(ports: tuple[int, ...]) -> list[int]:
    """Ports already listened on here: another dashboard's tunnel to the Pi, or its mock."""
    taken = []
    for port in ports:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                taken.append(port)
    return taken


def taken_message(ports: list[int]) -> str:
    return f"Ports {ports} are in use here: another dashboard is connected (to the Pi or a mock). Disconnect it first."


class Tunnel:
    """One ssh connection to the Pi at a saved connection's address, forwarding localhost ports to the same ports there."""

    def __init__(self, connection: dict, ports: tuple[int, ...]):
        self.target = f"{USER}@{connection['address']}"
        self.error: str | None = None
        self.connected = False
        self.closed = False
        self.command: RemoteCommand | None = None
        self.client = paramiko.SSHClient()
        self.servers: list[socketserver.ThreadingTCPServer] = []
        threading.Thread(target=self.run, args=(connection["address"], connection["password"], ports),
                         daemon=True).start()

    def run(self, address: str, password: str, ports: tuple[int, ...]) -> None:
        try:
            self.client.load_system_host_keys()
            self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            # a blank password falls back to the ssh agent and the default keys
            self.client.connect(address, 22, USER, password=password or None, timeout=5, banner_timeout=10,
                                auth_timeout=10, look_for_keys=not password, allow_agent=not password)
            transport = self.client.get_transport()
            assert transport is not None
            transport.set_keepalive(5)
            if taken := ports_taken(ports):
                self.error = taken_message(taken)
                self.close()
                return
            for port in ports:
                self.servers.append(forward_server(transport, port))
            self.connected = True
            if self.closed:  # disconnected while connecting
                self.close()
        except paramiko.AuthenticationException:
            self.error = f"{USER}'s password was refused: fix it in {SETTINGS_FILE}."
            self.close()
        except OSError as error:
            self.error = f"No answer from {address} ({error}). Is this computer on that connection's network?"
            self.close()
        except Exception as error:
            self.error = str(error) or type(error).__name__
            self.close()

    def alive(self) -> bool:
        """Still connecting, or connected with the ssh session up."""
        if self.closed:
            return False
        transport = self.client.get_transport()
        return not self.connected or (transport is not None and transport.is_active())

    def start(self, script: str) -> "RemoteCommand":
        """Copy this computer's exopt to the Pi, then run one of its scripts there (no git, no internet needed)."""
        try:
            self.send_code()
            warning = ""
        except Exception as error:
            warning = f"echo {shlex.quote(f'warning: copying exopt failed ({error}): running the copy on the Pi')}; "
        transport = self.client.get_transport()
        assert transport is not None
        # no project build: it needs hatchling from PyPI, and the Pi may be offline
        self.command = RemoteCommand(transport, (
            f'{warning}export PATH="$HOME/.local/bin:$PATH"; cd {CHECKOUT} && '
            "uv sync -q --frozen --inexact --no-install-project --no-install-package bofus --group controller && "
            f"PYTHONPATH=src exec uv run --no-sync python {shlex.quote(script)}"))
        return self.command

    def send_code(self) -> None:
        """Replace the Pi's COPIED files with this computer's, as one tar stream over ssh."""
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            for name in COPIED:
                tar.add(REPO / name, name, filter=lambda file: None if "__pycache__" in file.name else file)
            # bofus too, from this computer's environment: the Pi may be offline and can't fetch its git pin
            bofus = Path(importlib.util.find_spec("bofus").origin).parent
            tar.add(bofus, "src/bofus", filter=lambda file: None if "__pycache__" in file.name else file)
        stdin, stdout, stderr = self.client.exec_command(
            f"mkdir -p {CHECKOUT} && cd {CHECKOUT} && rm -rf src && tar -xzf -", timeout=60)
        stdin.write(archive.getvalue())
        stdin.channel.shutdown_write()
        if stdout.channel.recv_exit_status():
            raise OSError(stderr.read().decode().strip() or "tar failed")

    def close(self) -> None:
        # ctrl-c first, so the controller releases the drives before the session drops
        if self.command is not None and self.command.running():
            self.command.interrupt()
            self.command.wait(5)
        self.closed, self.connected = True, False
        for server in self.servers:
            server.shutdown()
            server.server_close()
        self.servers = []
        self.client.close()


class RemoteCommand:
    """A command in a pty on the Pi, so ctrl-c interrupts it as in a terminal."""

    def __init__(self, transport: paramiko.Transport, command: str):
        self.output = ""
        self.channel = transport.open_session()
        self.channel.get_pty(width=160)
        self.channel.exec_command(command)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self) -> None:
        try:
            while data := self.channel.recv(4096):
                text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\r", "", data.decode(errors="replace"))
                self.output = (self.output + text)[-KEPT:]
        except (OSError, EOFError, paramiko.SSHException):
            pass

    def running(self) -> bool:
        return not self.channel.closed and not self.channel.exit_status_ready()

    def exit_status(self) -> int | None:
        return self.channel.recv_exit_status() if self.channel.exit_status_ready() else None

    def interrupt(self) -> None:
        self.channel.send(b"\x03")

    def wait(self, timeout: float) -> None:
        self.channel.status_event.wait(timeout)


class Local:
    """This computer standing in for the Pi's Tunnel: its scripts run here on simulated legs, nothing forwarded."""

    target, connected = "simulated legs on this computer", True

    def __init__(self, ports: tuple[int, ...]):
        self.command: LocalCommand | None = None
        # the mock controller binds the ports itself; taken, this dashboard would reach whatever holds them
        taken = ports_taken(ports)
        self.closed = bool(taken)
        self.error = taken_message(taken) if taken else None

    def alive(self) -> bool:
        return not self.closed

    def start(self, script: str) -> "LocalCommand":
        self.command = LocalCommand(str(REPO / script))  # drives_mock swaps in the simulated drives
        return self.command

    def close(self) -> None:
        if self.command is not None and self.command.running():
            self.command.interrupt()
            self.command.wait(5)
            self.command.process.terminate()
            self.command.wait(2)  # its ports free for the next session
        self.closed = True


class LocalCommand:
    """A python script as a process on this computer, with RemoteCommand's interface."""

    def __init__(self, script: str):
        self.output = ""
        self.process = subprocess.Popen([sys.executable, "-u", "-m", "exopt.drives_mock", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, errors="replace")
        threading.Thread(target=self.read, daemon=True).start()

    def read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.output = (self.output + line)[-KEPT:]

    def running(self) -> bool:
        return self.process.poll() is None

    def exit_status(self) -> int | None:
        return self.process.poll()

    def interrupt(self) -> None:
        self.process.send_signal(signal.SIGINT)

    def wait(self, timeout: float) -> None:
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            pass


def forward_server(transport: paramiko.Transport, port: int) -> socketserver.ThreadingTCPServer:
    """Listen on localhost:port and pipe each connection to localhost:port on the Pi."""

    class Forward(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                channel = transport.open_channel("direct-tcpip", ("localhost", port), self.request.getpeername())
            except (OSError, paramiko.SSHException):
                return  # nothing listening on the Pi yet: the client retries

            # one thread per direction, plain blocking reads
            def upstream():
                pipe(self.request.recv, channel.sendall)
                channel.close()

            sender = threading.Thread(target=upstream, daemon=True)
            sender.start()
            pipe(channel.recv, self.request.sendall)
            try:
                self.request.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sender.join(timeout=1)
            channel.close()

    # rebind right after a disconnect despite TIME_WAIT
    server = socketserver.ThreadingTCPServer(("127.0.0.1", port), Forward, bind_and_activate=False)
    server.allow_reuse_address = server.daemon_threads = True
    try:
        server.server_bind()
        server.server_activate()
    except OSError:
        server.server_close()
        raise
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def pipe(receive, send) -> None:
    try:
        while data := receive(65536):
            send(data)
    except (OSError, EOFError, paramiko.SSHException):
        pass

