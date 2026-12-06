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

    def fake_extract(clip, model="full", use_cache=True, progress=None, max_people=1, seeds=None):
        asked[Path(clip).name] = max_people
        seq = seqs["ref" if "ref" in str(clip) else "comp"]
        n = max(max_people, len(seeds or []))  # like the real thing: no more people than asked for
        return PoseSeq(t=seq.t, kp=seq.kp[:, :n], world=seq.world[:, :n], width=seq.width, height=seq.height, fps=seq.fps)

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
    dp = json.loads((out / "dancer_poses.json").read_text())
    assert len(dp["reference"]["tracks"]) == 1 and len(dp["comparison"]["tracks"]) == 2
    assert len(dp["comparison"]["tracks"][1]) == T and len(dp["comparison"]["tracks"][1][0]) == 2 * len(dp["joints"])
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
    assert client.get("/api/jobs/abc123/dancer-poses").status_code == 200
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


# --- click-to-seed -------------------------------------------------------------------------
from dancecv.contract import Seed  # noqa: E402
from dancecv.pose import follow_seeds  # noqa: E402


def test_seeded_columns_follow_click_order_and_ignore_bystanders():
    T = 40
    dets = []
    for t in range(T):
        # left dancer, right dancer, and a bystander at x=380 who never gets clicked
        dets.append([(person(150), person(150)), (person(600), person(600)), (person(380), person(380))])
    seeds = [Seed(time=0.5, x=600 / 800, y=200 / 600), Seed(time=0.5, x=150 / 800, y=200 / 600)]  # right first
    kp, _ = _build_tracks(dets, 800, 600, max_people=2, fps=30, seeds=seeds, times=np.arange(T) / 30)
    assert kp.shape[:2] == (T, 2)  # the bystander has no column
    assert np.nanmedian(kp[:, 0, 11, 0]) == 600 and np.nanmedian(kp[:, 1, 11, 0]) == 150


def test_seeded_tracking_runs_both_ways_and_survives_a_crossing_gap():
    T = 60
    dets = []
    for t in range(T):
        frame = [(person(100 + 5 * t), person(0)), (person(700 - 5 * t), person(0))]  # they pass each other
        if t in (30, 31, 32):
            frame = frame[:1]  # the second dancer is hidden while passing
        dets.append(frame)
    # anchor at a moment when both are visible (frame 20); frames 30-32 hide the second dancer
    seeds = [Seed(time=20 / 30, x=(100 + 100) / 800, y=1 / 3), Seed(time=20 / 30, x=(700 - 100) / 800, y=1 / 3)]
    kp, _ = _build_tracks(dets, 800, 600, max_people=2, fps=30, seeds=seeds, times=np.arange(T) / 30)
    assert kp[0, 0, 11, 0] == 100 and kp[0, 1, 11, 0] == 700  # backwards to the start
    assert kp[59, 0, 11, 0] == 100 + 5 * 59 and kp[59, 1, 11, 0] == 700 - 5 * 59  # forwards, after the gap
    assert np.isnan(kp[31, 1, 11, 0])  # while hidden


def test_click_with_nobody_there_is_a_user_error():
    dets = [[(person(150), person(150))] for _ in range(20)]
    with pytest.raises(ValueError, match="dancer 1"):
        _build_tracks(dets, 800, 600, max_people=1, fps=30, seeds=[Seed(time=0, x=0.9, y=0.9)], times=np.arange(20) / 30)


def test_follow_seeds_reach_grows_while_missing():
    cents = [[c(0)], [], [], [], [], [c(130)]]  # gone for 4 frames, back 130 px away (reach 100 at first)
    ids = follow_seeds(cents, 0, {0: (0, c(0))}, max_dist=100, max_gap=3)
    assert ids[5] == [0]


def test_reseeding_replaces_pairings_and_remembers_clicks(job):
    out, _ = job
    seeds = [Seed(time=0.5, x=0.25, y=0.5), Seed(time=0.5, x=0.75, y=0.5)]
    pipeline.run_from_alignment(out / "alignment.json", out, debug=False, comparison_seeds=seeds)
    d = Dancers.model_validate_json((out / "dancers.json").read_text())
    assert d.comparison.seeds == seeds and d.reference.seeds == [] and d.comparison.max_people == 2
    assert [(p.reference, p.comparison) for p in d.pairs] == [(0, 0), (0, 1)]  # re-scored with the new dancers
    # a later re-score without new clicks keeps them
    pipeline.run_from_alignment(out / "alignment.json", out, debug=False, pairs=[(0, 1)])
    d = Dancers.model_validate_json((out / "dancers.json").read_text())
    assert d.comparison.seeds == seeds
    # [] returns to automatic tracking
    pipeline.run_from_alignment(out / "alignment.json", out, debug=False, comparison_seeds=[])
    assert Dancers.model_validate_json((out / "dancers.json").read_text()).comparison.seeds == []


def test_failed_reseed_leaves_earlier_results(job, monkeypatch):
    out, _ = job
    before = (out / "dancers.json").read_text()

    def boom(*a, **kw):
        raise ValueError("No one was found where you clicked for dancer 1.")

    monkeypatch.setattr(pipeline, "extract_poses", boom)
    with pytest.raises(ValueError):
        pipeline.run_from_alignment(out / "alignment.json", out, debug=False,
                                    comparison_seeds=[Seed(time=0, x=0.5, y=0.5)])
    assert (out / "dancers.json").read_text() == before and (out / "pairs" / "0-1" / "results.json").exists()


def test_seeds_endpoint(client, monkeypatch):
    calls = []

    def fake_run(alignment, out, params, debug, progress, **kw):
        calls.append(kw)
        if kw["comparison_seeds"] and kw["comparison_seeds"][0].x > 0.9:
            raise ValueError("No one was found where you clicked for dancer 1.")

    monkeypatch.setattr(app_mod, "run_from_alignment", fake_run)

    def wait():
        for _ in range(200):
            s = client.get("/api/jobs/abc123").json()
            if s["status"] in ("done", "error"):
                return s
            time.sleep(0.01)

    body = {"comparison": [{"time": 1.0, "x": 0.2, "y": 0.5}, {"time": 1.0, "x": 0.7, "y": 0.5}]}
    assert client.put("/api/jobs/abc123/seeds", json=body).status_code == 200
    s = wait()
    assert s["status"] == "done" and s["error"] is None
    assert calls[0]["reference_seeds"] is None and len(calls[0]["comparison_seeds"]) == 2
    # a click nobody is under: finishes "done" (results intact) with the reason
    assert client.put("/api/jobs/abc123/seeds", json={"comparison": [{"time": 1, "x": 0.95, "y": 0.5}]}).status_code == 200
    s = wait()
    assert s["status"] == "done" and "clicked" in s["error"]


def test_seeds_endpoint_validation(client):
    ok = {"time": 1.0, "x": 0.5, "y": 0.5}
    assert client.put("/api/jobs/abc123/seeds", json={}).status_code == 422
    assert client.put("/api/jobs/abc123/seeds", json={"comparison": [{**ok, "x": 1.5}]}).status_code == 422
    assert client.put("/api/jobs/abc123/seeds", json={"comparison": [ok] * 9}).status_code == 422
    assert client.put("/api/jobs/abc123/seeds", json={"comparison": [{**ok, "time": 99}]}).status_code == 422


def test_duplicate_detection_of_one_person_is_dropped():
    from dancecv.pose import drop_duplicates

    def torso_person(x, conf):
        kp = np.full((N_LANDMARKS, 3), np.nan, dtype=np.float32)
        kp[[11, 12]] = [[x, 100, conf], [x + 10, 100, conf]]
        kp[[23, 24]] = [[x, 300, conf], [x + 10, 300, conf]]  # torso 200 px long
        return kp, kp

    frame = [torso_person(300, 0.7), torso_person(340, 0.9), torso_person(700, 0.8)]  # first two: one person
    kept = drop_duplicates(frame)
    assert len(kept) == 2
    assert sorted(float(k[0][11, 0]) for k in kept) == [340.0, 700.0]  # the more confident of the pair stays


def test_a_missed_dancer_is_not_replaced_by_the_neighbour():
    T = 30
    dets = []
    for t in range(T):
        frame = [(person(150), person(150)), (person(300), person(300))]  # clicked dancer, unclicked neighbour 150 px away
        if 10 <= t < 15:
            frame = frame[1:]  # the clicked dancer is not detected for a few frames
        dets.append(frame)
    kp, _ = _build_tracks(dets, 800, 600, max_people=1, fps=30, times=np.arange(T) / 30,
                          seeds=[Seed(time=0, x=150 / 800, y=200 / 600)])
    assert kp.shape[1] == 1
    assert np.isnan(kp[10:15, 0, 11, 0]).all()  # missing, not the neighbour
    assert (kp[[0, 9, 15, 29], 0, 11, 0] == 150).all()


def test_click_on_a_dancer_missed_in_that_frame_anchors_on_a_nearby_one():
    T = 40
    dets = []
    for t in range(T):
        frame = [(person(150), person(150)), (person(600), person(600))]
        if 15 <= t <= 24:
            frame = frame[:1]  # the right dancer is not detected around the clicked moment (frame 20)
        dets.append(frame)
    seeds = [Seed(time=20 / 30, x=150 / 800, y=200 / 600), Seed(time=20 / 30, x=600 / 800, y=200 / 600)]
    kp, _ = _build_tracks(dets, 800, 600, max_people=2, fps=30, seeds=seeds, times=np.arange(T) / 30)
    assert (kp[[0, 10, 30, 39], 0, 11, 0] == 150).all() and (kp[[0, 10, 30, 39], 1, 11, 0] == 600).all()
    assert np.isnan(kp[20, 1, 11, 0])  # still missing where the detector missed her
    # nobody within 0.7 s: a user-facing error naming the dancer
    far = [[(person(150), person(150))] * 1 for _ in range(T)]
    with pytest.raises(ValueError, match="dancer 2"):
        _build_tracks(far, 800, 600, max_people=2, fps=30, seeds=seeds, times=np.arange(T) / 30)


def test_clicking_again_later_corrects_drift():
    T = 60
    dets = []
    for t in range(T):
        # Two dancers 40 px apart who cross while hidden (frames 25-34) and come out swapped.
        a, b = (100, 140) if t < 25 else (140, 100)
        frame = [(person(a), person(a)), (person(b), person(b))] if not 25 <= t < 35 else []
        dets.append(frame)
    times = np.arange(T) / 30
    first = [Seed(time=0.0, x=100 / 800, y=1 / 3), Seed(time=0.0, x=140 / 800, y=1 / 3)]
    kp, _ = _build_tracks(dets, 800, 600, 2, 30, seeds=first, times=times)
    assert kp[50, 0, 11, 0] == 100  # one set of clicks: dancer 1 is taken to be whoever is nearest, wrongly
    again = first + [Seed(time=50 / 30, x=140 / 800, y=1 / 3), Seed(time=50 / 30, x=100 / 800, y=1 / 3)]
    kp, _ = _build_tracks(dets, 800, 600, 2, 30, seeds=again, times=times)
    assert kp[10, 0, 11, 0] == 100 and kp[10, 1, 11, 0] == 140  # before the crossing: from the first clicks
    assert kp[55, 0, 11, 0] == 140 and kp[55, 1, 11, 0] == 100  # after: from the second clicks
    assert kp.shape[1] == 2


def test_inconsistent_repeat_clicks_are_rejected():
    dets = [[(person(100), person(100)), (person(300), person(300))] for _ in range(30)]
    sd = lambda t, x: Seed(time=t, x=x / 800, y=1 / 3)  # noqa: E731
    with pytest.raises(ValueError, match="same dancers"):
        _build_tracks(dets, 800, 600, 2, 30, seeds=[sd(0, 100), sd(0, 300), sd(0.5, 100)], times=np.arange(30) / 30)


def test_clicks_are_limited_to_the_dancers_chosen_at_upload(client):
    ok = {"time": 1.0, "x": 0.5, "y": 0.5}
    r = client.put("/api/jobs/abc123/seeds", json={"reference": [ok, {**ok, "x": 0.2}]})  # reference was uploaded as 1 dancer
    assert r.status_code == 422 and "1 dancer" in r.json()["detail"]
    r = client.put("/api/jobs/abc123/seeds", json={"comparison": [ok, {**ok, "x": 0.2}, {**ok, "x": 0.8}]})  # comparison: 2
    assert r.status_code == 422 and "at most 2" in r.json()["detail"]


def test_chosen_dancer_count_survives_reseeding_with_fewer_clicks(job):
    out, _ = job
    pipeline.run_from_alignment(out / "alignment.json", out, debug=False,
                                comparison_seeds=[Seed(time=0.5, x=0.25, y=0.5)])
    d = Dancers.model_validate_json((out / "dancers.json").read_text())
    assert d.comparison.max_people == 2  # still the limit for the next round of clicks


def test_dancer_count_can_be_set_with_the_clicks(client, monkeypatch):
    calls = []
    monkeypatch.setattr(app_mod, "run_from_alignment", lambda *a, **kw: calls.append(kw))
    ok = {"time": 1.0, "x": 0.5, "y": 0.5}
    # reference uploaded as 1 dancer; raising the count in the same request allows clicking 2
    r = client.put("/api/jobs/abc123/seeds", json={"reference": [ok, {**ok, "x": 0.2}], "reference_dancers": 2})
    assert r.status_code == 200
    for _ in range(200):
        if calls:
            break
        time.sleep(0.01)
    assert calls[0]["reference_dancers"] == 2 and len(calls[0]["reference_seeds"]) == 2
    # a count alone (no clicks) is a valid request; an out-of-range count is not
    assert client.put("/api/jobs/abc123/seeds", json={"comparison_dancers": 3}).status_code == 200
    assert client.put("/api/jobs/abc123/seeds", json={"comparison_dancers": 9}).status_code == 422
    assert client.put("/api/jobs/abc123/seeds", json={"comparison_dancers": 0}).status_code == 422


def test_changing_the_count_retracks_automatically_and_drops_old_pairings(job):
    out, asked = job
    assert (out / "pairs" / "0-1" / "results.json").exists()  # from comparison_dancers=2
    pipeline.run_from_alignment(out / "alignment.json", out, debug=False, comparison_dancers=1, comparison_seeds=[])
    d = Dancers.model_validate_json((out / "dancers.json").read_text())
    assert d.comparison.max_people == 1 and [(p.reference, p.comparison) for p in d.pairs] == [(0, 0)]
    assert not (out / "pairs").exists()
    assert asked["comp_clip.mp4"] == 1
