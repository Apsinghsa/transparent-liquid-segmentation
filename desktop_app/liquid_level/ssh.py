"""Start the GPU service and forward a local socket through an SSH session."""

import base64
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import select
import shlex
import socket
from threading import Event, Thread
import time

import paramiko
from PySide6.QtCore import QObject, Signal


LOOPBACK = "127.0.0.1"
READY = re.compile(rb"Uvicorn running on http://127\.0\.0\.1:(\d+) \(")
TERMINAL_COLOR = re.compile(rb"\x1b\[[0-9;]*m")
STARTUP_TIMEOUT = 60


@dataclass(frozen=True)
class SshSettings:
    host: str = ""
    user: str = ""
    app_dir: str = ""
    port: int = 22
    gpu: int = 0
    key: str = ""


@dataclass
class HostKeyPrompt:
    host: str
    fingerprint: str
    answered: Event = field(default_factory=Event)
    approved: bool = False


class HostKeyPolicy(paramiko.MissingHostKeyPolicy):
    def __init__(self, ask, stopping):
        self.ask = ask
        self.stopping = stopping

    def missing_host_key(self, _client, hostname, key):
        fingerprint = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
        prompt = HostKeyPrompt(hostname, f"{key.get_name()} SHA256:{fingerprint}")
        self.ask(prompt)
        while not self.stopping.is_set():
            if prompt.answered.wait(0.2):
                if prompt.approved:
                    return
                break
        raise paramiko.SSHException("SSH host key was not approved")


def remote_command(settings):
    return (
        f"cd {shlex.quote(settings.app_dir)} && exec ./.venv/bin/python -m liquid_level.server "
        f"--device cuda:{settings.gpu} --host {LOOPBACK} --port 0"
    )


def wait_for_server(channel, stopping):
    deadline = time.monotonic() + STARTUP_TIMEOUT
    output = b""
    while not stopping.is_set() and time.monotonic() < deadline:
        if channel.recv_ready():
            data = channel.recv(8192)
            output = (output + data)[-16384:]
            match = READY.search(TERMINAL_COLOR.sub(b"", output))
            if match:
                return int(match[1])
        elif channel.exit_status_ready():
            # Keep the last lines so a missing checkpoint or CUDA error is visible.
            log = TERMINAL_COLOR.sub(b"", output).decode(errors="replace").strip().splitlines()
            detail = "\n".join(log[-6:]) or "No output from the GPU service"
            raise RuntimeError(f"GPU service exited during startup.\n{detail}")
        else:
            stopping.wait(0.05)
    if not stopping.is_set():
        raise RuntimeError("GPU service did not start within 60 seconds")
    return None


def forward(connection, transport, port, stopping, report):
    try:
        with connection:
            destination = (LOOPBACK, port)
            with transport.open_channel("direct-tcpip", destination, connection.getpeername(), timeout=5) as channel:
                channel.settimeout(5)
                connection.settimeout(5)
                while not stopping.is_set():
                    ready, _, _ = select.select([connection, channel], [], [], 0.2)
                    for source in ready:
                        data = source.recv(65536)
                        if not data:
                            return
                        target = channel if source is connection else connection
                        target.sendall(data)
    except (OSError, EOFError, paramiko.SSHException) as exc:
        if not stopping.is_set():
            report(f"SSH forwarding failed: {exc}")


class SshConnection(QObject):
    status = Signal(str)
    host_key = Signal(object)
    ready = Signal(str)
    finished = Signal(str)

    def __init__(self, settings, password, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._password = password
        self.stopping = Event()
        self.worker = Thread(target=self._run, name="gpu-ssh", daemon=True)

    def start(self):
        self.worker.start()

    def stop(self):
        self.stopping.set()

    def _run(self):
        error = ""
        settings = self.settings
        try:
            self.status.emit("Connecting over SSH")
            with paramiko.SSHClient() as ssh:
                known_hosts = Path.home() / ".ssh" / "known_hosts"
                if known_hosts.is_file():
                    ssh.load_system_host_keys(str(known_hosts))
                ssh.set_missing_host_key_policy(HostKeyPolicy(self.host_key.emit, self.stopping))
                try:
                    ssh.connect(
                        settings.host, settings.port, settings.user,
                        password=self._password or None, key_filename=settings.key or None,
                        allow_agent=not (self._password or settings.key),
                        look_for_keys=not (self._password or settings.key),
                        timeout=8, banner_timeout=8, auth_timeout=10, channel_timeout=8,
                    )
                finally:
                    self._password = ""
                if self.stopping.is_set():
                    return
                self.status.emit("Starting GPU service")
                transport = ssh.get_transport()
                transport.set_keepalive(10)
                with transport.open_session(timeout=8) as service:
                    # A PTY ties the foreground GPU process to this SSH session.
                    service.get_pty()
                    service.exec_command(remote_command(settings))
                    remote_port = wait_for_server(service, self.stopping)
                    if remote_port is not None:
                        self._serve(transport, service, remote_port)
                    if self.stopping.is_set() and not service.closed:
                        service.settimeout(0.5)
                        try:
                            service.send(b"\x03")
                        except OSError:
                            pass
        except paramiko.BadHostKeyException:
            error = "SSH host key differs from the key in known_hosts. Verify it with the GPU host administrator."
        except paramiko.AuthenticationException:
            error = "SSH authentication failed. Check the username, password or SSH key."
        except (OSError, EOFError, paramiko.SSHException, RuntimeError) as exc:
            error = str(exc)
        finally:
            self._password = ""
            if self.stopping.is_set():
                error = ""
            self.stopping.set()
            self.finished.emit(error)

    def _serve(self, transport, service, remote_port):
        with socket.create_server((LOOPBACK, 0), backlog=4) as listener:
            listener.settimeout(0.2)
            local_port = listener.getsockname()[1]
            self.ready.emit(f"ws://{LOOPBACK}:{local_port}/measure")
            while not self.stopping.is_set():
                if service.recv_ready():
                    service.recv(8192)
                if service.exit_status_ready() or not transport.is_active():
                    raise RuntimeError("SSH connection or GPU service closed")
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue
                Thread(
                    target=forward,
                    args=(connection, transport, remote_port, self.stopping, self.status.emit),
                    name="gpu-ssh-forward", daemon=True,
                ).start()
