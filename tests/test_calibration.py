"""Calibration set storage, fitting, and the rating API."""
import json

import pytest

from dancecv import calibration as cal
from dancecv.calibration import Annotation


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "CALIBRATION_DIR", tmp_path / "calibration")
    return tmp_path


def ann(who, label, **kw):
    return Annotation(annotator=who, label=label, **kw)


def test_consensus_majority_and_ties():
    assert cal.consensus([ann("a", "good"), ann("b", "good"), ann("c", "different")]) == "good"
    assert cal.consensus([ann("a", "good"), ann("b", "different")]) == "different"  # tie -> lower median
    assert cal.consensus([ann("a", "good"), ann("b", "similar"), ann("c", "different")]) == "similar"
    assert cal.consensus([]) is None


def test_upsert_replaces_same_annotator(root):
    cal.upsert_annotation("job/x", ann("Nat", "good"), results_path=None, score=90.0)
    cal.upsert_annotation("job/x", ann("nat ", "similar"), results_path=None, score=None)
    cal.upsert_annotation("job/x", ann("wei", "good"), results_path=None, score=None)
    pair = cal.load_labels().pairs[0]
    assert [a.label for a in pair.annotations] == ["similar", "good"]
    assert pair.score == 90.0  # kept when a later save has no score
    assert pair.annotations[0].created


def test_fit_bands_separates_ordered_classes():
    scores = [95, 92, 88, 75, 70, 66, 50, 45, 40]
    labels = ["good"] * 3 + ["similar"] * 3 + ["different"] * 3
    bands, acc = cal.fit_bands(scores, labels)
    assert acc == 1.0
    assert 50 < bands["different_below"] <= 66
    assert 75 < bands["good_from"] <= 88


def test_fit_bands_prefers_defaults_on_ties():
    bands, acc = cal.fit_bands([100.0, 40.0], ["good", "different"])
    assert acc == 1.0
    assert bands == {"different_below": 60.0, "good_from": 80.0}


def test_spearman():
    assert cal.spearman([1, 2, 3, 4], [0, 1, 1, 2]) == pytest.approx(0.9487, abs=1e-3)
    assert cal.spearman([1, 2], [0, 1]) is None


def results_json(score, fps=10.0):
    return {"overall_score": sum(score) / len(score), "fps": fps, "params": {"smooth_s": 0.1},
            "frames": {"t": [i / fps for i in range(len(score))], "score": score, "part_scores": {p: score for p in
                                                       ["left_arm", "right_arm", "left_leg", "right_leg", "torso",
                                                        "head"]}}}


def test_flag_sweep_against_marked_moments():
    # 10 fps; frames 20-40 are bad (score 30), the rest score 70.
    score = [70.0] * 20 + [30.0] * 20 + [70.0] * 20
    res = results_json(score)
    a = ann("a", "similar", reviewed_full_video=True, moments=[cal.Moment(start=2.0, end=4.0)])
    out = cal.flag_sweep([(res, a)], thresholds=(50, 75))
    by = {r["flag_threshold"]: r for r in out["sweep"]}
    assert by[50]["precision"] == 1.0 and by[50]["recall"] == 1.0
    assert by[75]["precision"] < 0.5  # flags everything
    assert out["recommended"] == 50


def test_fit_is_provisional_without_enough_human_pairs(root):
    for i, (s, lab) in enumerate([(100, "good"), (58, "different")]):
        cal.upsert_annotation(f"synthetic/{i}", ann("construction", lab), results_path=None, score=s,
                              source="synthetic")
    cal.upsert_annotation("job/a", ann("nat", "similar"), results_path=None, score=70)
    t = cal.fit(repo_root=root)
    assert t["provisional"] and t["fitted_on"] == "human + synthetic"
    assert t["n_human_pairs"] == 1 and t["n_synthetic_pairs"] == 2
    assert any("need" in r for r in t["provisional_reasons"])
    assert all(p["label"] == p["predicted"] for p in t["pairs"])


def test_fit_uses_only_human_pairs_once_enough(root):
    cal.upsert_annotation("synthetic/0", ann("construction", "good"), results_path=None, score=10,
                          source="synthetic")  # would wreck the fit if it were used
    for i, (s, lab) in enumerate([(95, "good"), (90, "good"), (85, "good"), (72, "similar"), (68, "similar"),
                                  (64, "similar"), (50, "different"), (40, "different")]):
        cal.upsert_annotation(f"job/{i}", ann("nat", lab), results_path=None, score=s)
    t = cal.fit(repo_root=root)
    assert not t["provisional"] and t["fitted_on"] == "human"
    assert t["balanced_accuracy"] == 1.0
    assert t["spearman_score_vs_label"] > 0.9


def test_fit_reads_current_score_from_results(root):
    (root / "r.json").write_text(json.dumps(results_json([40.0] * 10)))
    cal.upsert_annotation("job/a", ann("nat", "different"), results_path="r.json", score=99.0)
    t = cal.fit(repo_root=root)
    assert t["pairs"][0]["score"] == 40.0


def test_api_roundtrip(root, monkeypatch):
    from fastapi.testclient import TestClient

    import server.app as app_mod

    jobs = root / "jobs"
    (jobs / "abc123").mkdir(parents=True)
    (jobs / "abc123" / "results.json").write_text(json.dumps(results_json([70.0] * 10)))
    monkeypatch.setattr(app_mod, "JOBS_DIR", jobs)
    client = TestClient(app_mod.app)

    r = client.get("/api/calibration")
    assert r.status_code == 200 and r.json()["provisional"] and "good" in r.json()["guidelines"]

    body = {"annotator": "nat", "label": "similar", "notes": "arms late", "reviewed_full_video": True,
            "moments": [{"start": 0.2, "end": 0.6}],
            "segment_feedback": [{"start": 0.0, "end": 0.1, "verdict": "false_alarm"}],
            "description": "cover 1"}
    r = client.put("/api/jobs/abc123/annotations", json=body)
    assert r.status_code == 200, r.text
    got = client.get("/api/jobs/abc123/annotations").json()
    assert got["description"] == "cover 1"
    assert got["annotations"][0]["label"] == "similar"
    pair = cal.load_labels().pairs[0]
    assert pair.pair_id == "job/abc123" and pair.score == 70.0

    assert client.put("/api/jobs/abc123/annotations", json={**body, "label": "great"}).status_code == 422
    assert client.put("/api/jobs/nope/annotations", json=body).status_code == 404
    assert client.get("/api/jobs/abc123/poses").status_code == 404
