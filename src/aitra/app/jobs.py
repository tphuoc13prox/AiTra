"""Slow work the page asks for and collects later, instead of holding one long request open.

A phone browser may drop a request that stays silent for about a minute, or when the screen locks.
So the upload returns a job id at once and the page asks for the result every few seconds.

- Ids are 192 random bits (``secrets``): everyone on the Wi-Fi can reach the app, nobody can guess or
  list jobs.
- The same work sent twice (double tap, retry after a lost answer) gets the job that is already there,
  while it runs or when it ended well. A failed one, or one answered by a fallback, runs again.
- Results live in memory only: at most ``max_jobs``, for ``ttl_s`` after they end. After a restart
  every id is unknown.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("aitra.app")


class TooManyJobs(RuntimeError):
    """Too much work is already waiting."""


@dataclass
class Job:
    key: str
    id: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    started: float = field(default_factory=time.monotonic)
    ended: float | None = None
    status: int | None = None  # the HTTP status the direct endpoint would have had
    body: Any = None
    reusable: bool = False
    done: threading.Event = field(default_factory=threading.Event)

    def view(self) -> dict[str, Any]:
        out = {"id": self.id, "state": "done" if self.done.is_set() else "running",
               "seconds": round((self.ended or time.monotonic()) - self.started, 1)}
        return out | {"status": self.status, "body": self.body} if self.done.is_set() else out


# Does the work; returns (HTTP status, JSON body, may the same request reuse this result?).
Work = Callable[[], tuple[int, Any, bool]]


class Jobs:
    def __init__(self, max_jobs: int = 30, max_running: int = 4, ttl_s: float = 3600):
        self.max_jobs, self.max_running, self.ttl_s = max_jobs, max_running, ttl_s
        self._jobs: dict[str, Job] = {}  # oldest first
        self._lock = threading.Lock()

    def submit(self, key: str, work: Work) -> Job:
        with self._lock:
            self._clean()
            for job in self._jobs.values():
                if job.key == key and (not job.done.is_set() or job.reusable):
                    return job
            if sum(not j.done.is_set() for j in self._jobs.values()) >= self.max_running:
                raise TooManyJobs
            job = Job(key)
            self._jobs[job.id] = job
            self._clean()
        threading.Thread(target=self._run, args=(job, work), name="aitra-job", daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            self._clean()
            return self._jobs.get(job_id)

    def _run(self, job: Job, work: Work) -> None:
        try:
            job.status, job.body, job.reusable = work()
        except Exception:  # noqa: BLE001 - the page must get an answer, whatever broke
            log.exception("job failed")
            job.status, job.body = 500, {"detail": "App trên laptop gặp lỗi. Hãy thử lại."}
        job.ended = time.monotonic()
        job.done.set()

    def _clean(self) -> None:
        """Forget results that are too old, then the oldest ones above the limit. Never a running job."""
        now = time.monotonic()
        ended = [j for j in self._jobs.values() if j.done.is_set()]
        for j in ended:
            if now - j.ended > self.ttl_s or len(self._jobs) > self.max_jobs:  # type: ignore[operator]
                del self._jobs[j.id]
