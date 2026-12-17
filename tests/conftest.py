"""A test that hangs fails, with every thread's stack, instead of stopping the whole run in silence.

16 Dec: two full runs hung early (after ~19 and ~44 tests) while the real-model app was running on
the same laptop; the reruns passed. No pytest-timeout in the env, so this small guard does the same
job: after ``AITRA_TEST_TIMEOUT`` seconds (default 300; 0 turns it off) it prints all thread stacks to the real
stderr and raises ``TestHung`` in the test; if the test is stuck in C code and cannot take the
exception, the run ends 30 s later with exit code 3 (better than a run that never returns).
"""

from __future__ import annotations

import ctypes
import faulthandler
import os
import threading

import pytest

LIMIT_S = float(os.environ.get("AITRA_TEST_TIMEOUT", "300"))  # slowest test today: ~60 s
GRACE_S = float(os.environ.get("AITRA_TEST_GRACE", "30"))
_stderr_fd: int | None = None  # the terminal's stderr, kept before pytest captures fd 2 during tests


class TestHung(Exception):  # noqa: N818 - reads well in a failure line
    __test__ = False  # not a test class


def pytest_configure(config):
    global _stderr_fd
    _stderr_fd = os.dup(2)  # capture is suspended here, so this is the real stderr


def _say(text: str) -> None:
    os.write(_stderr_fd if _stderr_fd is not None else 2, text.encode("utf-8", "replace"))


@pytest.fixture(autouse=True)
def _hang_guard(request):
    if LIMIT_S <= 0:
        yield
        return
    done = threading.Event()
    main = threading.get_ident()

    def watch() -> None:
        if done.wait(LIMIT_S):
            return
        _say(f"\n*** {request.node.nodeid} still running after {LIMIT_S:g} s. Stacks of all threads:\n")
        faulthandler.dump_traceback(file=_stderr_fd if _stderr_fd is not None else 2, all_threads=True)
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(main), ctypes.py_object(TestHung))
        if not done.wait(GRACE_S):
            _say(f"*** {request.node.nodeid} did not stop {GRACE_S:g} s later; ending the run (exit code 3).\n")
            os._exit(3)

    threading.Thread(target=watch, name="aitra-hang-guard", daemon=True).start()
    try:
        yield
    finally:
        done.set()
