"""POST /api/jobs: file or TikTok sources, upload limits, the job queue, errors, restart recovery."""
import json
import time

import pytest
from fastapi.testclient import TestClient

import server.app as app_mod

VIDEO = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64  # contents don't matter: the pipeline is faked


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "JOBS_DIR", tmp_path / "jobs")
    app_mod._jobs.clear()
    app_mod._pending.clear()
    calls = {"align": [], "download": []}

    def fake_align(ref, comp, out, offset=None, **kw):
        calls["align"].append((ref.name, comp.name, offset))
        (out / "alignment.json").write_text("{}")

    monkeypatch.setattr(app_mod, "align_videos", fake_align)
    monkeypatch.setattr(app_mod, "run_from_alignment", lambda *a, **kw: None)

    def fake_download(url, dst):
        calls["download"].append(url)
        dst.write_bytes(VIDEO)
        return dst

    monkeypatch.setattr(app_mod, "download_tiktok", fake_download)
    c = TestClient(app_mod.app)
    c.calls = calls
    return c


def files(**names):
    return {name: (f"{name}.mp4", body, "video/mp4") for name, body in names.items()}


def wait(client, job_id):
    for _ in range(200):
        s = client.get(f"/api/jobs/{job_id}").json()
        if s["status"] in ("done", "error"):
            return s
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_upload_runs_job_and_frees_the_slot(client):
    r = client.post("/api/jobs", files=files(reference=VIDEO, comparison=VIDEO))
    assert r.status_code == 200
    s = wait(client, r.json()["job_id"])
    assert s["status"] == "done"
    assert client.calls["align"] == [("reference.mp4", "comparison.mp4", None)]
    assert not app_mod._pending


def test_tiktok_links_are_downloaded_by_the_job(client):
    url = "https://www.tiktok.com/@someone/video/123"
    r = client.post("/api/jobs", files=files(comparison=VIDEO), data={"reference_url": url})
    assert wait(client, r.json()["job_id"])["status"] == "done"
    assert client.calls["download"] == [url]
    assert client.calls["align"] == [("reference.mp4", "comparison.mp4", None)]


@pytest.mark.parametrize("data,upload", [
    ({}, {}),  # nothing
    ({}, {"reference": VIDEO}),  # comparison missing
    ({"reference_url": "https://www.tiktok.com/@a/video/1"}, {"reference": VIDEO, "comparison": VIDEO}),  # both
    ({"reference_url": "https://example.com/video/1"}, {"comparison": VIDEO}),  # not TikTok
    ({"reference_url": "http://www.tiktok.com/@a/video/1"}, {"comparison": VIDEO}),  # not HTTPS
    ({"reference_url": "https://www.tiktok.com/"}, {"comparison": VIDEO}),  # not a video
])
def test_invalid_sources_are_rejected(client, data, upload):
    r = client.post("/api/jobs", files=files(**upload) if upload else None, data=data)
    assert r.status_code == 422
    assert not app_mod._pending


def test_upload_limits(client, monkeypatch):
    r = client.post("/api/jobs", files=files(reference=VIDEO, comparison=b""))
    assert r.status_code == 422 and "empty" in r.json()["detail"]
    monkeypatch.setattr(app_mod, "MAX_UPLOAD_BYTES", 10)
    r = client.post("/api/jobs", files=files(reference=VIDEO, comparison=VIDEO))
    assert r.status_code == 413
    # The half-saved job is removed and its queue slot released.
    assert not list(app_mod.JOBS_DIR.iterdir())
    assert not app_mod._pending


def test_queue_cap(client, monkeypatch):
    monkeypatch.setattr(app_mod, "MAX_PENDING_JOBS", 0)
    r = client.post("/api/jobs", files=files(reference=VIDEO, comparison=VIDEO))
    assert r.status_code == 429


def test_error_messages(client, monkeypatch):
    def unaligned(*a, **kw):
        raise ValueError("Not enough consistent musical sections to align these clips.")

    monkeypatch.setattr(app_mod, "align_videos", unaligned)
    r = client.post("/api/jobs", files=files(reference=VIDEO, comparison=VIDEO))
    assert wait(client, r.json()["job_id"])["error"] == "Not enough consistent musical sections to align these clips."

    def crash(*a, **kw):
        raise KeyError("frames")

    monkeypatch.setattr(app_mod, "align_videos", crash)
    r = client.post("/api/jobs", files=files(reference=VIDEO, comparison=VIDEO))
    error = wait(client, r.json()["job_id"])["error"]
    assert error.startswith("Processing failed (KeyError)") and "frames" not in error


def test_manual_offset_is_passed_to_the_aligner(client):
    r = client.post("/api/jobs", files=files(reference=VIDEO, comparison=VIDEO), data={"offset_seconds": "0.5"})
    assert wait(client, r.json()["job_id"])["status"] == "done"
    assert client.calls["align"] == [("reference.mp4", "comparison.mp4", 0.5)]


def test_limits_come_from_config(client):
    from dancecv import config
    assert client.get("/api/limits").json() == {"max_upload_mb": config.MAX_UPLOAD_MB,
                                                "min_video_seconds": config.MIN_VIDEO_SECONDS,
                                                "max_video_seconds": config.MAX_VIDEO_SECONDS,
                                                "max_dancers": config.MAX_DANCERS}


def test_results_params_filled_from_defaults(client):
    from dancecv.config import Params
    d = app_mod.JOBS_DIR / "old"
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({"params": {"flag_threshold": 55.0}}))
    params = client.get("/api/jobs/old/results").json()["params"]
    assert params == {**Params().to_dict(), "flag_threshold": 55.0}


def test_restart_recovery(client):
    def job(job_id, status, results=False):
        d = app_mod.JOBS_DIR / job_id
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"job_id": job_id, "status": status, "progress": 0.5}))
        if results:
            (d / "results.json").write_text("{}")

    job("midpose", "pose")
    job("rescoring", "scoring", results=True)
    job("finished", "done", results=True)
    app_mod._recover_interrupted_jobs()
    app_mod._jobs.clear()
    get = lambda j: client.get(f"/api/jobs/{j}").json()  # noqa: E731
    assert get("midpose")["status"] == "error" and "restarted" in get("midpose")["error"]
    assert get("rescoring")["status"] == "done"
    assert get("finished")["status"] == "done"


def test_env_file_sets_missing_variables_only(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# comment\nexport DANCECV_TEST_A="one"\nDANCECV_TEST_B=two\nDANCECV_TEST_C=\nnot a line\n')
    monkeypatch.delenv("DANCECV_TEST_A", raising=False)
    monkeypatch.setenv("DANCECV_TEST_B", "already")
    names = app_mod.load_env_file(f)
    import os
    assert names == ["DANCECV_TEST_A"] and os.environ["DANCECV_TEST_A"] == "one"
    assert os.environ["DANCECV_TEST_B"] == "already"
    assert app_mod.load_env_file(tmp_path / "missing") == []
    monkeypatch.delenv("DANCECV_TEST_A")
