"""Processes: a helper must not outlive the run that started it."""

import os
import signal
import subprocess
import sys
import time

import pytest

from eegproof import machine

HELPER = """
import sys, time
from pathlib import Path
from eegproof import machine

def beat(file):
    for i in range(3000):
        Path(file).write_text(str(i))
        time.sleep(0.02)

if __name__ == "__main__":
    machine.end_with(int(sys.argv[2]), every=0.1)
    with machine.pool(1) as workers:
        workers.submit(beat, sys.argv[1]).result()
"""
STARTER = """
import os, subprocess, sys, time
subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2], str(os.getpid())], start_new_session=True)
while not os.path.exists(sys.argv[2]):
    time.sleep(0.05)
"""


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="process groups exist on Linux and macOS only")
def test_a_helper_and_its_worker_end_with_the_run(tmp_path):
    """The run starts a helper and ends at once.

    The worker of the helper writes a number 50 times per second, for a minute if nobody stops it.
    """
    helper, file = tmp_path / "helper.py", tmp_path / "beat.txt"
    helper.write_text(HELPER)
    subprocess.run([sys.executable, "-c", STARTER, str(helper), str(file)], timeout=120, check=True)
    for _ in range(40):
        before = file.read_text()
        time.sleep(0.5)
        if file.read_text() == before:
            return
    raise AssertionError("the worker is still there")


def test_when_a_helper_ends(monkeypatch):
    calls, parents = [], iter([7, 7, 7, 1])
    monkeypatch.setattr(os, "getppid", lambda: next(parents))
    monkeypatch.setattr(os, "getpgid", lambda _: os.getpid(), raising=False)
    monkeypatch.setattr(os, "killpg", lambda *a: calls.append(a), raising=False)
    monkeypatch.setattr(os, "_exit", calls.append)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    machine.end_with(7, every=0.01).join(10)
    assert calls == [(0, 9), 1] and next(parents, None) is None
    monkeypatch.setattr(os, "getppid", lambda: 5)
    assert machine.end_with(7) is None  # started in another way: nothing to watch, and nothing is stopped
