"""Calibration set: human "good / similar / different" ratings of scored pairs, and score bands fitted to them.

calibration/labels.json (tracked in git) holds one entry per reference-cover pair. Each entry has one
annotation per annotator, so several people can rate the same pair independently:

  {"pair_id": "job/<id>", "source": "human", "description": "...",
   "results_path": "outputs/jobs/<id>/results.json",   # repo-relative; null if not available
   "score": 60.9,                                       # overall score when it was rated (fallback)
   "annotations": [{"annotator": "natalie", "label": "similar", "notes": "...",
                    "reviewed_full_video": true,
                    "moments": [{"start": 3.1, "end": 4.0}],            # out-of-sync moments the rater saw
                    "segment_feedback": [{"start": 2.7, "end": 3.8, "verdict": "correct"}],
                    "created": "2026-11-20T15:00:00Z"}]}

source "synthetic" marks controlled cases whose label follows from how they were made (a video vs
itself, vs its mirror, vs itself shifted). They are useful sanity anchors but are NOT human judgments,
and fitting only counts them when there are too few human pairs (the result is then "provisional").

fit() turns the set into calibration/thresholds.json:
  * score bands: score < different_below -> "different", >= good_from -> "good", else "similar",
    chosen to maximise balanced accuracy against the consensus labels;
  * Spearman correlation between score and label, per-label score ranges, inter-rater agreement;
  * a frame-level sweep of the flag threshold against the moments raters marked (precision/recall/F1).
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from dancecv.config import REPO_ROOT, Params

CALIBRATION_DIR = Path(os.environ.get("DANCECV_CALIBRATION_DIR", REPO_ROOT / "calibration"))
LABELS = ("different", "similar", "good")  # ordinal order
ORDINAL = {label: i for i, label in enumerate(LABELS)}
GUIDELINES = {
    "good": "Same choreography, on the beat, moves clearly recognisable. Small differences in style, "
            "body shape or camera angle are fine, and so is dancing it mirrored.",
    "similar": "Clearly attempting the same choreography, but with noticeable mistakes: some moves wrong "
               "or missing, sloppy shapes, or off the beat in places.",
    "different": "Mostly not the same choreography, or so far off the beat / so incomplete that it would "
                 "not pass as a cover.",
}
MIN_HUMAN_PAIRS = 8  # fewer than this (or a missing label) -> thresholds are provisional
# Uncalibrated bands: the flag threshold and the "good" score from Params.
DEFAULT_BANDS = {"different_below": Params().flag_threshold, "good_from": Params().good_score}
FLAG_SWEEP = tuple(range(40, 86, 5))

Label = Literal["good", "similar", "different"]
_lock = threading.Lock()


class Moment(BaseModel):
    start: float
    end: float


class SegmentFeedback(Moment):
    verdict: Literal["correct", "false_alarm"]


class Annotation(BaseModel):
    annotator: str = Field(min_length=1, max_length=60)
    label: Label
    notes: str = Field(default="", max_length=2000)
    reviewed_full_video: bool = False  # True: unmarked moments count as "in sync" for the flag sweep
    moments: list[Moment] = Field(default_factory=list)
    segment_feedback: list[SegmentFeedback] = Field(default_factory=list)
    created: str = ""


class Pair(BaseModel):
    pair_id: str
    source: Literal["human", "synthetic"] = "human"
    description: str = ""
    results_path: Optional[str] = None
    score: Optional[float] = None
    annotations: list[Annotation] = Field(default_factory=list)


class LabelSet(BaseModel):
    schema_version: int = 1
    labels: list[str] = Field(default_factory=lambda: list(LABELS))
    guidelines: dict[str, str] = Field(default_factory=lambda: dict(GUIDELINES))
    pairs: list[Pair] = Field(default_factory=list)


# ------------------------------------------------------------------------------------- storage
def labels_path(root: Path | None = None) -> Path:
    return (root or CALIBRATION_DIR) / "labels.json"


def thresholds_path(root: Path | None = None) -> Path:
    return (root or CALIBRATION_DIR) / "thresholds.json"


def load_labels(root: Path | None = None) -> LabelSet:
    p = labels_path(root)
    return LabelSet.model_validate_json(p.read_text()) if p.exists() else LabelSet()


def save_labels(ls: LabelSet, root: Path | None = None) -> None:
    p = labels_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(ls.model_dump_json(indent=2) + "\n")
    tmp.replace(p)


def upsert_annotation(pair_id: str, annotation: Annotation, *, results_path: str | None, score: float | None,
                      description: str = "", source: str = "human", root: Path | None = None) -> Pair:
    """Add or replace (same annotator) an annotation for a pair; creates the pair if needed."""
    annotation = annotation.model_copy(update={
        "annotator": annotation.annotator.strip(),
        "created": annotation.created or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    with _lock:
        ls = load_labels(root)
        pair = next((p for p in ls.pairs if p.pair_id == pair_id), None)
        if pair is None:
            pair = Pair(pair_id=pair_id, source=source, description=description)
            ls.pairs.append(pair)
        pair.results_path = results_path or pair.results_path
        pair.score = score if score is not None else pair.score
        if description:
            pair.description = description
        key = annotation.annotator.lower()
        pair.annotations = [a for a in pair.annotations if a.annotator.lower() != key] + [annotation]
        save_labels(ls, root)
        return pair


# ------------------------------------------------------------------------------------- analysis
def consensus(annotations: list[Annotation]) -> Optional[str]:
    """Majority label; ties resolve to the median ordinal (lower of the two middle values)."""
    if not annotations:
        return None
    ords = sorted(ORDINAL[a.label] for a in annotations)
    counts = np.bincount(ords, minlength=len(LABELS))
    top = np.flatnonzero(counts == counts.max())
    return LABELS[int(top[0])] if len(top) == 1 else LABELS[ords[(len(ords) - 1) // 2]]


def spearman(x: list[float], y: list[float]) -> Optional[float]:
    if len(x) < 3:
        return None

    def rank(v):
        v = np.asarray(v, float)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for val in np.unique(v):  # average ranks for ties
            idx = v == val
            r[idx] = r[idx].mean()
        return r

    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def classify(score: float, bands: dict) -> str:
    if score < bands["different_below"]:
        return "different"
    return "good" if score >= bands["good_from"] else "similar"


def balanced_accuracy(scores: list[float], labels: list[str], bands: dict) -> float:
    recalls = []
    for lab in LABELS:
        idx = [i for i, l in enumerate(labels) if l == lab]
        if idx:
            recalls.append(np.mean([classify(scores[i], bands) == lab for i in idx]))
    return float(np.mean(recalls)) if recalls else float("nan")


def fit_bands(scores: list[float], labels: list[str]) -> tuple[dict, float]:
    """Cut points maximising balanced accuracy; ties broken towards the uncalibrated defaults."""
    if not scores:
        return dict(DEFAULT_BANDS), float("nan")
    u = sorted(set(scores))
    cands = sorted({0.0, 100.01, *[(a + b) / 2 for a, b in zip(u, u[1:])], *(DEFAULT_BANDS.values())})
    best, best_key = dict(DEFAULT_BANDS), None
    for lo in cands:
        for hi in cands:
            if hi < lo:
                continue
            bands = {"different_below": round(lo, 2), "good_from": round(hi, 2)}
            acc = balanced_accuracy(scores, labels, bands)
            dist = abs(lo - DEFAULT_BANDS["different_below"]) + abs(hi - DEFAULT_BANDS["good_from"])
            key = (round(acc, 9), -dist)
            if best_key is None or key > best_key:
                best, best_key = bands, key
    return best, best_key[0]


def _load_results(pair: Pair, repo_root: Path) -> Optional[dict]:
    if not pair.results_path:
        return None
    p = Path(pair.results_path)
    p = p if p.is_absolute() else repo_root / p
    return json.loads(p.read_text()) if p.exists() else None


def _human_bad_frames(ann: Annotation, n: int, fps: float) -> Optional[np.ndarray]:
    """Per-frame human label: 1 = out of sync, 0 = in sync, -1 = unknown. None if nothing usable."""
    lab = np.full(n, 0 if ann.reviewed_full_video else -1)
    marked = False
    for fb in ann.segment_feedback:
        lab[int(round(fb.start * fps)):int(round(fb.end * fps))] = 1 if fb.verdict == "correct" else 0
        marked = True
    for m in ann.moments:
        lab[int(round(m.start * fps)):int(round(m.end * fps))] = 1
        marked = True
    return lab if (marked or ann.reviewed_full_video) else None


def flag_sweep(items: list[tuple[dict, Annotation]], thresholds=FLAG_SWEEP) -> Optional[dict]:
    """Frame-level precision/recall/F1 of flagged segments vs rater-marked moments, per flag threshold."""
    from dancecv.segments import find_segments

    prepared = []
    for res, ann in items:
        fr, fps = res["frames"], float(res["fps"])
        score = np.array([np.nan if v is None else v for v in fr["score"]], float)
        parts = {p: np.array([np.nan if v is None else v for v in s], float) for p, s in fr["part_scores"].items()}
        human = _human_bad_frames(ann, len(score), fps)
        if human is not None:
            prepared.append((score, parts, fps, human, res.get("params", {})))
    if not prepared:
        return None
    rows = []
    for thr in thresholds:
        tp = fp = fn = 0
        for score, parts, fps, human, rp in prepared:
            known = {k: rp[k] for k in ("smooth_s", "min_segment_s", "merge_gap_s") if k in rp}
            segs, _ = find_segments(score, parts, fps, Params(flag_threshold=float(thr), **known))
            pred = np.zeros(len(score), bool)
            for g in segs:
                pred[g.i0:g.i1] = True
            ok = (human >= 0) & np.isfinite(score)
            tp += int((pred & (human == 1) & ok).sum())
            fp += int((pred & (human == 0) & ok).sum())
            fn += int((~pred & (human == 1) & ok).sum())
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
        rows.append({"flag_threshold": thr, "precision": None if prec is None else round(prec, 3),
                     "recall": None if rec is None else round(rec, 3), "f1": round(f1, 3)})
    best = max(rows, key=lambda r: (r["f1"], -abs(r["flag_threshold"] - Params().flag_threshold)))
    return {"recommended": best["flag_threshold"], "f1": best["f1"], "annotations_used": len(prepared),
            "sweep": rows}


def fit(root: Path | None = None, repo_root: Path = REPO_ROOT) -> dict:
    """Fit score bands and the flag threshold to the label set; returns the thresholds.json dict."""
    ls = load_labels(root)
    rows = []  # (pair, score, consensus label)
    disagreements = rated_multi = 0
    sweep_items = []
    for pair in ls.pairs:
        label = consensus(pair.annotations)
        if label is None:
            continue
        res = _load_results(pair, repo_root)
        score = res["overall_score"] if res and res.get("overall_score") is not None else pair.score
        if score is None:
            continue
        rows.append((pair, float(score), label))
        if len(pair.annotations) > 1:
            rated_multi += 1
            disagreements += len({a.label for a in pair.annotations}) > 1
        if res:
            sweep_items += [(res, a) for a in pair.annotations]

    human = [r for r in rows if r[0].source == "human"]
    human_labels = {r[2] for r in human}
    provisional = len(human) < MIN_HUMAN_PAIRS or human_labels != set(LABELS)
    fit_rows = rows if provisional else human  # synthetic anchors only fill in while data is scarce
    scores, labels = [r[1] for r in fit_rows], [r[2] for r in fit_rows]
    bands, bacc = fit_bands(scores, labels)
    per_label = {}
    for lab in LABELS:
        s = [r[1] for r in fit_rows if r[2] == lab]
        per_label[lab] = ({"n": len(s), "mean": round(float(np.mean(s)), 1), "min": round(min(s), 1),
                           "max": round(max(s), 1)} if s else {"n": 0})
    rho = spearman(scores, [ORDINAL[l] for l in labels])
    reasons = []
    if len(human) < MIN_HUMAN_PAIRS:
        reasons.append(f"only {len(human)} human-rated pair{'s' if len(human) != 1 else ''} (need {MIN_HUMAN_PAIRS})")
    missing = [l for l in LABELS if l not in human_labels]
    if missing:
        reasons.append("no human-rated '" + "', '".join(missing) + "' pairs")
    return {
        "schema_version": 1,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provisional": provisional,
        "provisional_reasons": reasons,
        "n_pairs": len(rows),
        "n_human_pairs": len(human),
        "n_synthetic_pairs": len(rows) - len(human),
        "fitted_on": "human + synthetic" if provisional else "human",
        "score_bands": bands,
        "balanced_accuracy": None if not np.isfinite(bacc) else round(bacc, 3),
        "spearman_score_vs_label": None if rho is None else round(rho, 3),
        "per_label": per_label,
        "rater_agreement": {"pairs_with_multiple_raters": rated_multi,
                            "pairs_with_disagreement": disagreements},
        "flag_threshold": flag_sweep(sweep_items),
        "pairs": [{"pair_id": p.pair_id, "source": p.source, "score": round(s, 1), "label": l,
                   "predicted": classify(s, bands)} for p, s, l in rows],
    }


def load_thresholds(root: Path | None = None) -> dict:
    """thresholds.json if fitted, else uncalibrated defaults (always marked provisional)."""
    p = thresholds_path(root)
    if p.exists():
        return json.loads(p.read_text())
    return {"schema_version": 1, "provisional": True, "provisional_reasons": ["not fitted yet (run calibrate.py)"],
            "n_pairs": 0, "n_human_pairs": 0, "score_bands": dict(DEFAULT_BANDS), "flag_threshold": None}
