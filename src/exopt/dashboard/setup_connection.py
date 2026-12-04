"""The Pi over ssh, in-process: saved connections, forwarded ports, its copy of exopt; or simulated legs here."""

from pathlib import Path
import importlib.util
import io
import json
import os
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
KEPT = 20000  # characters of the controller's output kept
REPO = Path(__file__).resolve().parents[3]
COPIED = ("src", "pyproject.toml", "uv.lock")  # what the Pi runs: this computer's files as they are, committed or not
CONTROLLER = "exopt.controller.control_loop"
# how the dashboard starts and interrupts its child processes: on Windows only ctrl-break reaches another process
NEW_GROUP = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else {}
INTERRUPT = signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT
MOCK = "mock"  # a connection's address for simulated legs on this computer
KNOWN_ADDRESSES = {"10.42.0.1": "the Pi's hotspot", "10.43.0.1": "ethernet cable to the Pi", MOCK: "simulated legs here"}


def load_connections() -> list[dict]:
    """This computer's saved ways to the Pi, one per network or device: [{name, address, password}]."""
    try:
        return json.loads(SETTINGS_FILE.read_text())["connections"]
    except (OSError, ValueError, KeyError):
        return []


def save_connections(connections: list[dict]) -> None:
    """Replace the saved connections, readable only by this user (they hold passwords)."""
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.touch()
    SETTINGS_FILE.chmod(0o600)
    SETTINGS_FILE.write_text(json.dumps(dict(connections=connections), indent=1))


def ports_in_use(ports: tuple[int, ...]) -> str | None:
    """Why the ports can't be used, if any is already listened on here: another dashboard's tunnel or mock."""
    taken = []
    for port in ports:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                taken.append(port)
    if taken:
        return f"Ports {taken} are in use here: another dashboard is connected (to the Pi or a mock). Disconnect it first."
    return None


class Tunnel:
    """One ssh connection to the Pi, forwarding localhost ports to the same ports there, and the controller it runs."""

    def __init__(self, connection: dict, ports: tuple[int, ...]):
        self.target = f"{USER}@{connection['address']}"
        self.error: str | None = None
        self.connected = False
        self.closed = False
        self.output = ""
        self.channel: paramiko.Channel | None = None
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
            if error := ports_in_use(ports):
                self.error = error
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

    def start(self) -> None:
        """Copy this computer's exopt to the Pi, then run the controller there in a pty, so ctrl-c interrupts it."""
        try:
            self.send_code()
            warning = ""
        except Exception as error:
            warning = f"echo {shlex.quote(f'warning: copying exopt failed ({error}): running the copy on the Pi')}; "
        transport = self.client.get_transport()
        assert transport is not None
        # no project build: it needs hatchling from PyPI, and the Pi may be offline
        self.output, self.channel = "", transport.open_session()
        self.channel.get_pty(width=160)
        self.channel.exec_command(
            f'{warning}export PATH="$HOME/.local/bin:$PATH"; cd {CHECKOUT} && '
            "uv sync -q --frozen --inexact --no-install-project --no-install-package bofus --group controller && "
            f"PYTHONPATH=src exec uv run --no-sync python -m {CONTROLLER}")
        threading.Thread(target=self.read, args=(self.channel,), daemon=True).start()

    def read(self, channel: paramiko.Channel) -> None:
        try:
            while (data := channel.recv(4096)) and channel is self.channel:
                text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\r", "", data.decode(errors="replace"))
                self.output = (self.output + text)[-KEPT:]
        except (OSError, EOFError, paramiko.SSHException):
            pass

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

    def running(self) -> bool:
        return self.channel is not None and not self.channel.closed and not self.channel.exit_status_ready()

    def exit_status(self) -> int | None:
        return self.channel.recv_exit_status() if self.channel and self.channel.exit_status_ready() else None

    def interrupt(self) -> None:
        self.channel.send(b"\x03")

    def close(self) -> None:
        # ctrl-c first, so the controller releases the drives before the session drops
        if self.running():
            self.interrupt()
            self.channel.status_event.wait(5)
        self.closed, self.connected = True, False
        for server in self.servers:
            server.shutdown()
            server.server_close()
        self.servers = []
        self.client.close()


class Local:
    """This computer standing in for the Pi's Tunnel: the controller runs here on simulated legs, nothing forwarded."""

    target, connected = "simulated legs on this computer", True

    def __init__(self, ports: tuple[int, ...]):
        self.output = ""
        self.process: subprocess.Popen | None = None
        # the mock controller binds the ports itself; taken, this dashboard would reach whatever holds them
        self.error = ports_in_use(ports)
        self.closed = self.error is not None

    def alive(self) -> bool:
        return not self.closed

    def start(self) -> None:
        self.output = ""
        self.process = subprocess.Popen([sys.executable, "-u", "-m", "exopt.controller.drives_mock"],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                        **NEW_GROUP)
        threading.Thread(target=self.read, args=(self.process,), daemon=True).start()

    def read(self, process: subprocess.Popen) -> None:
        for line in process.stdout:
            if process is self.process:
                self.output = (self.output + line)[-KEPT:]

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def exit_status(self) -> int | None:
        return self.process.poll() if self.process else None

    def interrupt(self) -> None:
        self.process.send_signal(INTERRUPT)

    def close(self) -> None:
        if self.running():
            self.interrupt()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()  # its ports free for the next session
        self.closed = True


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

    # rebind right after a disconnect despite TIME_WAIT; on Windows the flag would allow a second listener instead
    server = socketserver.ThreadingTCPServer(("127.0.0.1", port), Forward, bind_and_activate=False)
    server.allow_reuse_address, server.daemon_threads = os.name != "nt", True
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

