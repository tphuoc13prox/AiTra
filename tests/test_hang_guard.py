"""The guard in conftest.py: a hung test fails with the stacks, a test stuck in C code ends the run."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

SLOW = '''
import threading
import time


def test_loops_in_python():
    while True:
        time.sleep(0.05)


def test_after_the_hung_one_still_runs():
    assert True


def test_stuck_in_c():
    lock = threading.Lock()
    lock.acquire()
    lock.acquire()  # never returns; an exception cannot reach this thread here
'''


def run(tmp_path: Path, *select: str) -> subprocess.CompletedProcess:
    shutil.copy(Path(__file__).with_name("conftest.py"), tmp_path / "conftest.py")
    (tmp_path / "test_slow.py").write_text(SLOW, encoding="utf-8")
    env = {**os.environ, "AITRA_TEST_TIMEOUT": "1", "AITRA_TEST_GRACE": "1", "PYTHONUTF8": "1"}
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path),
                           *(f"test_slow.py::{t}" for t in select)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)


def test_a_hung_test_fails_with_the_stacks_and_the_run_goes_on(tmp_path):
    r = run(tmp_path, "test_loops_in_python", "test_after_the_hung_one_still_runs")
    assert r.returncode == 1 and "1 failed, 1 passed" in r.stdout and "TestHung" in r.stdout
    assert "test_loops_in_python still running after 1 s" in r.stderr and "test_slow.py" in r.stderr


def test_a_test_stuck_in_c_ends_the_run(tmp_path):
    r = run(tmp_path, "test_stuck_in_c", "test_after_the_hung_one_still_runs")
    assert r.returncode == 3 and "did not stop 1 s later" in r.stderr and "in test_stuck_in_c" in r.stderr
