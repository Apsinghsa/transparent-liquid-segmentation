"""The GPU service announces its assigned port through an SSH terminal."""

from collections import deque
from importlib.util import find_spec
from threading import Event
import unittest

HAS_PARAMIKO = find_spec("paramiko") is not None
if HAS_PARAMIKO:
    from liquid_level.ssh import wait_for_server


class StartupChannel:
    def __init__(self, *chunks):
        self.chunks = deque(chunks)

    def recv_ready(self):
        return bool(self.chunks)

    def recv(self, _size):
        return self.chunks.popleft()

    def exit_status_ready(self):
        return not self.chunks


@unittest.skipUnless(HAS_PARAMIKO, "Optional SSH development dependencies are not installed")
class SshStartupTests(unittest.TestCase):
    def test_reads_assigned_port_from_fragmented_terminal_output(self):
        channel = StartupChannel(
            b"INFO: Uvicorn running on \x1b[1mhttp://127.", b"0.0.1:41235\x1b[0m (Press CTRL+C to quit)\r\n",
        )
        self.assertEqual(wait_for_server(channel, Event()), 41235)

    def test_reports_startup_failure_without_terminal_markup(self):
        channel = StartupChannel(b"\x1b[31mERROR\x1b[0m: checkpoint missing\r\n")
        with self.assertRaisesRegex(RuntimeError, "ERROR: checkpoint missing"):
            wait_for_server(channel, Event())
