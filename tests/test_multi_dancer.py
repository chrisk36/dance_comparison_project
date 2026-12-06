"""Several dancers: person tracking, pairing, per-pair results and the pair endpoints."""
import json
from pathlib import Path
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server.app as app_mod
from dancecv import pipeline
from dancecv.contract import Alignment, Dancers, save_alignment
from dancecv.normalize import MP_INDICES
from dancecv.pose import N_LANDMARKS, PoseSeq, _build_tracks, assign_tracks
from tests.test_explain import FPS, dancer


def c(x, y=100.0):
    return np.array([x, y])


def test_tracks_keep_identity_when_detection_order_flips():
    # Two people far apart; the detector lists them in a different order every other frame.
    frames = [[c(100), c(500)] if t % 2 == 0 else [c(502), c(101)] for t in range(10)]
    ids = assign_tracks(frames, max_dist=80, max_gap=3)
    for t in range(0, 10, 2):
        assert ids[t] == [ids[0][0], ids[0][1]] and ids[0][0] != ids[0][1]
    for t in range(1, 10, 2):
        assert ids[t] == [ids[0][1], ids[0][0]]


def test_new_track_for_far_detection_and_track_survives_a_gap():
    ids = assign_tracks([[c(100)], [], [], [c(105)], [c(900)]], max_dist=80, max_gap=3)
    assert ids[3] == ids[0]  # reappears after two empty frames: same person
    assert ids[4][0] != ids[0][0]  # 800 px away: a new person


def person(x: float) -> np.ndarray:
    kp = np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)
    for i in (11, 12, 23, 24):
        kp[i] = [x, 200, 1.0]
    return kp


def test_build_tracks_orders_left_to_right_and_drops_passers_by():
    T = 40
    dets = []
    for t in range(T):
        frame = [(person(600), person(600)), (person(150), person(150))]  # right one listed first
        if t == 5:
            frame.append((person(380), person(380)))  # a one-frame false detection
        dets.append(frame)
    kp, _ = _build_tracks(dets, 800, 600, max_people=3, fps=30)
    assert kp.shape[:2] == (T, 2)
    assert np.nanmedian(kp[:, 0, 11, 0]) == 150 and np.nanmedian(kp[:, 1, 11, 0]) == 600
    assert np.isfinite(kp[:, :, 11, 0]).all()


def test_default_pairs():
    assert pipeline.default_pairs(1, 3) == [(0, 0), (0, 1), (0, 2)]
    assert pipeline.default_pairs(2, 3) == [(0, 0), (1, 1)]
    assert pipeline.default_pairs(1, 1) == [(0, 0)]


# --- pipeline and API on synthetic poses -------------------------------------------------
T = 90


def fake_seq(people: list[np.ndarray], x_offsets: list[float]) -> PoseSeq:
    kp = np.full((T, len(people), N_LANDMARKS, 3), np.nan, dtype=np.float32)
    for p, (pts, dx) in enumerate(zip(people, x_offsets)):
        kp[:, p, MP_INDICES, :2] = pts[:T] + [dx, 0]
        kp[:, p, MP_INDICES, 2] = 1.0
    return PoseSeq(t=np.arange(T) / FPS, kp=kp, world=np.zeros_like(kp), width=800, height=600, fps=FPS)


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A finished 1-reference / 2-comparison-dancer job: comparison dancer 0 copies the reference, 1 does not."""
    ref = dancer(T, seed=1)
    seqs = {"ref": fake_seq([ref], [0]), "comp": fake_seq([ref, dancer(T, seed=7)], [0, 300])}
    asked = {}

    def fake_extract(clip, model="full", use_cache=True, progress=None, max_people=1):
        asked[Path(clip).name] = max_people
        return seqs["ref" if "ref" in str(clip) else "comp"]

    monkeypatch.setattr(pipeline, "extract_poses", fake_extract)
    out = tmp_path / "job"
    out.mkdir()
    (out / "ref_clip.mp4").write_bytes(b"x")
    (out / "comp_clip.mp4").write_bytes(b"x")
    al = Alignment(reference_video="r.mp4", comparison_video="c.mp4", offset_seconds=0, overlap_start_ref=0,
                   overlap_end_ref=T / FPS, reference_fps=FPS, comparison_fps=FPS, alignment_confidence=1.0,
                   reference_trimmed=str(out / "ref_clip.mp4"), comparison_trimmed=str(out / "comp_clip.mp4"))
    save_alignment(al, out / "alignment.json")
    pipeline.run_from_alignment(out / "alignment.json", out, debug=False, reference_dancers=1, comparison_dancers=2)
    return out, asked


def test_every_comparison_dancer_is_scored_against_the_reference(job):
    out, asked = job
    assert asked == {"ref_clip.mp4": 1, "comp_clip.mp4": 2}
    d = Dancers.model_validate_json((out / "dancers.json").read_text())
    assert d.primary == "0-0"
    assert [(p.reference, p.comparison) for p in d.pairs] == [(0, 0), (0, 1)]
    assert d.pairs[0].overall_score > d.pairs[1].overall_score  # the copy scores higher than a different dance
    assert (out / "results.json").exists() and (out / "pairs" / "0-1" / "results.json").exists()
    assert (out / "pairs" / "0-1" / "poses.json").exists()
    assert [len(t.centre) for t in d.comparison.dancers] == [T, T]
    # media paths of a pair point back at the job's clips
    media = json.loads((out / "pairs" / "0-1" / "results.json").read_text())["media"]
    assert ((out / "pairs" / "0-1") / media["comparison_trimmed"]).resolve() == (out / "comp_clip.mp4").resolve()


def test_unknown_dancer_is_a_user_error(job):
    out, _ = job
    with pytest.raises(ValueError, match="no dancer"):
        pipeline.run_from_alignment(out / "alignment.json", out, debug=False, pairs=[(0, 5)])


@pytest.fixture
def client(job, monkeypatch):
    out, _ = job
    jobs = out.parent / "jobs"
    (jobs / "abc123").mkdir(parents=True)
    import shutil
    shutil.copytree(out, jobs / "abc123", dirs_exist_ok=True)
    (jobs / "abc123" / "status.json").write_text(json.dumps({"job_id": "abc123", "status": "done", "progress": 1.0}))
    monkeypatch.setattr(app_mod, "JOBS_DIR", jobs)
    app_mod._jobs.clear()
    return TestClient(app_mod.app)


def test_results_and_poses_per_pair(client):
    primary = client.get("/api/jobs/abc123/results").json()["overall_score"]
    other = client.get("/api/jobs/abc123/results", params={"pair": "0-1"}).json()["overall_score"]
    assert primary != other
    assert client.get("/api/jobs/abc123/results", params={"pair": "0-0"}).json()["overall_score"] == primary
    assert client.get("/api/jobs/abc123/poses", params={"pair": "0-1"}).status_code == 200
    d = client.get("/api/jobs/abc123/dancers").json()
    assert d["primary"] == "0-0" and len(d["pairs"]) == 2


def test_bad_pair_keys(client):
    assert client.get("/api/jobs/abc123/results", params={"pair": "../x"}).status_code == 422
    assert client.get("/api/jobs/abc123/results", params={"pair": "3-3"}).status_code == 404


def test_new_pair_is_scored_on_request(client):
    r = client.post("/api/jobs/abc123/pairs", json={"reference": 0, "comparison": 0})
    assert r.json() == {"job_id": "abc123", "pair": "0-0", "started": False}  # already there
    assert client.post("/api/jobs/abc123/pairs", json={"reference": 0, "comparison": 4}).status_code == 422
    (app_mod.JOBS_DIR / "abc123" / "pairs" / "0-1" / "results.json").unlink()  # pretend 0-1 was never scored
    d = Dancers.model_validate_json((app_mod.JOBS_DIR / "abc123" / "dancers.json").read_text())
    d.pairs = [p for p in d.pairs if p.comparison == 0]
    (app_mod.JOBS_DIR / "abc123" / "dancers.json").write_text(d.model_dump_json())
    r = client.post("/api/jobs/abc123/pairs", json={"reference": 0, "comparison": 1})
    assert r.json()["started"] is True
    for _ in range(300):
        if client.get("/api/jobs/abc123").json()["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert client.get("/api/jobs/abc123").json()["status"] == "done"
    assert client.get("/api/jobs/abc123/results", params={"pair": "0-1"}).status_code == 200
    assert len(client.get("/api/jobs/abc123/dancers").json()["pairs"]) == 2


def test_dancer_counts_validated(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "JOBS_DIR", tmp_path / "jobs")
    c = TestClient(app_mod.app)
    v = b"\x00" * 64
    r = c.post("/api/jobs", files={"reference": ("r.mp4", v, "video/mp4"), "comparison": ("c.mp4", v, "video/mp4")},
               data={"comparison_dancers": "9"})
    assert r.status_code == 422
