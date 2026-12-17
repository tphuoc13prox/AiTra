"""Photo and sentence as jobs: an id at once, the result later, never the same work twice. Fakes, CPU only."""

import tempfile
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aitra.app.interfaces import Engines
from aitra.app.jobs import Jobs, TooManyJobs
from aitra.app.main import create_app
from aitra.app.models import Engine
from aitra.app.stubs import DEMO_RECEIPTS

LAU = DEMO_RECEIPTS["lau"][1]


def photo(data=b"one"):
    return {"image": ("a.jpg", b"\xff\xd8\xff" + data if data else b"", "image/jpeg")}


class SlowReader:
    """Waits for ``go``; keeps the files it was given."""

    def __init__(self):
        self.go, self.seen, self.fail = threading.Event(), [], False

    def __call__(self, path):
        self.seen.append(Path(path))
        assert self.go.wait(10)
        if self.fail:
            raise RuntimeError("no")
        return LAU


def app_with(reader, *fallbacks, **kw):
    return create_app(Engines([Engine("vlm", fn=reader), *fallbacks], [Engine("rules", spec="aitra.app.engines:rules_parser")]), **kw)


def finish(client, job):
    end = time.time() + 10
    while job["state"] != "done":
        assert time.time() < end, "timed out"
        time.sleep(0.02)
        job = client.get(f"/api/jobs/{job['id']}").json()
    return job


def test_photo_job_gives_an_id_then_the_same_answer_as_the_direct_call():
    reader = SlowReader()
    client = TestClient(app_with(reader))
    job = client.post("/api/jobs/read", files=photo()).json()
    assert job["state"] == "running" and job["body"] is None and len(job["id"]) >= 32
    reader.go.set()
    done = finish(client, job)
    direct = client.post("/api/read", files=photo()).json()
    assert done["status"] == 200 and done["body"]["receipt"] == direct["receipt"] and done["body"]["engine"] == "vlm"
    assert not any(p.exists() for p in reader.seen)  # photos deleted after reading
    assert finish(client, job)["body"] == done["body"]  # can be collected again, e.g. after a reload
    assert client.get(f"/api/jobs/{job['id']}").headers["cache-control"] == "no-store"


def test_same_photo_twice_is_read_once():
    reader = SlowReader()
    client = TestClient(app_with(reader))
    a, b = (client.post("/api/jobs/read", files=photo()).json() for _ in range(2))
    other = client.post("/api/jobs/read", files=photo(b"two")).json()
    assert a["id"] == b["id"] != other["id"]
    reader.go.set()
    finish(client, a), finish(client, other)
    assert client.post("/api/jobs/read", files=photo()).json()["id"] == a["id"]  # also once it is done
    assert len(reader.seen) == 2


def test_failed_or_fallback_answer_is_tried_again():
    reader = SlowReader()
    reader.fail = True
    reader.go.set()
    client = TestClient(app_with(reader))
    bad = finish(client, client.post("/api/jobs/read", files=photo()).json())
    assert bad["status"] == 422 and "hóa đơn" in bad["body"]["detail"]
    assert client.post("/api/jobs/read", files=photo()).json()["id"] != bad["id"]
    client = TestClient(app_with(reader, Engine("ocr", fn=lambda p: LAU)))
    by_ocr = finish(client, client.post("/api/jobs/read", files=photo()).json())
    reader.fail = False
    again = finish(client, client.post("/api/jobs/read", files=photo()).json())
    assert (by_ocr["body"]["engine"], again["body"]["engine"]) == ("ocr", "vlm")


def test_sentence_job():
    client = TestClient(app_with(SlowReader()))
    req = {"receipt": LAU.model_dump(), "sentence": "Phước, Khôi chia đều"}
    job = client.post("/api/jobs/split", json=req).json()
    assert job["state"] == "done" and job["body"]["engine"] == "rules"  # fast engines need no second request
    assert client.post("/api/jobs/split", json=req).json()["id"] == job["id"]
    req["receipt"]["total"] += 50_000
    wrong = finish(client, client.post("/api/jobs/split", json=req).json())
    assert wrong["status"] == 409 and not wrong["body"]["check"]["ok"]


def test_unknown_job_and_bad_upload():
    client = TestClient(app_with(SlowReader()))
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs").status_code in (404, 405)  # no listing
    assert client.post("/api/jobs/read", files=photo(b"")).status_code == 422


def test_too_much_waiting_work_is_refused():
    reader = SlowReader()
    client = TestClient(app_with(reader, jobs=Jobs(max_running=2)))
    running = [client.post("/api/jobs/read", files=photo(bytes([i]))).json() for i in (1, 2)]
    assert client.post("/api/jobs/read", files=photo(b"3")).status_code == 503
    reader.go.set()
    for j in running:
        finish(client, j)
    assert client.post("/api/jobs/read", files=photo(b"3")).status_code == 200


def test_stopping_the_app_deletes_the_photo_being_read():
    reader = SlowReader()
    with TestClient(app_with(reader)) as client:
        client.post("/api/jobs/read", files=photo())
        assert reader.seen[0].exists() and reader.seen[0].parent == Path(tempfile.gettempdir())
    assert not reader.seen[0].exists()
    reader.go.set()


def test_results_are_kept_for_a_limited_time_and_number(monkeypatch):
    jobs = Jobs(max_jobs=2, ttl_s=100)

    def run(key):
        j = jobs.submit(key, lambda: (200, {}, True))
        assert j.done.wait(5)
        return j

    a, b, c = run("a"), run("b"), run("c")
    assert jobs.get(a.id) is None and jobs.get(b.id) and jobs.get(c.id)
    c.ended -= 101
    assert jobs.get(c.id) is None and jobs.get(b.id)


def test_a_crash_in_a_job_is_an_answer():
    jobs = Jobs(max_running=1)
    j = jobs.submit("a", lambda: 1 / 0)
    assert j.done.wait(5) and j.status == 500
    gate = threading.Event()
    slow = jobs.submit("b", lambda: (gate.wait(5), None, False))
    with pytest.raises(TooManyJobs):
        jobs.submit("c", lambda: (200, {}, True))
    gate.set()
    assert slow.done.wait(5)
