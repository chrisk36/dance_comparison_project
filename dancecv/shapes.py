"""Body shapes: how body parts sit relative to each other, which no single limb's direction shows.

Feet together vs apart tilts each leg by only half the opening; hands meeting in front of the chest
changes each arm a little; turning to the side barely moves any limb's 2-D direction. Each shape is
one number per frame, compared between the two dancers. The scorer treats each as a pseudo-limb
(see scoring.LIMBS), the explainer reports differences in a flagged moment, and the coach turns
them into advice. Everything about a shape is defined here once.

All measures are left/right symmetric, so mirroring the dancer doesn't change them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from dancecv.normalize import J


def _mid(pts: np.ndarray, a: str, b: str) -> np.ndarray:
    return (pts[:, J[a]] + pts[:, J[b]]) / 2


def _torso_len(pts: np.ndarray) -> np.ndarray:
    return np.linalg.norm(_mid(pts, "l_shoulder", "r_shoulder") - _mid(pts, "l_hip", "r_hip"), axis=1)


def stance(pts: np.ndarray) -> np.ndarray:
    """Angle between the legs in degrees, middle of the hips to each ankle (0 = feet together)."""
    hip = _mid(pts, "l_hip", "r_hip")
    a, b = pts[:, J["l_ankle"]] - hip, pts[:, J["r_ankle"]] - hip
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def hands(pts: np.ndarray) -> np.ndarray:
    """Distance between the wrists, in torso lengths (0 = hands together)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.linalg.norm(pts[:, J["l_wrist"]] - pts[:, J["r_wrist"]], axis=1) / _torso_len(pts)


def facing(pts: np.ndarray) -> np.ndarray:
    """How square to the camera the shoulders are: 1 = facing it (or facing away), ~0.3 = side-on.

    Shoulder width over torso length, divided by the same dancer's widest (90th percentile), so body
    proportions and camera distance cancel out.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.linalg.norm(pts[:, J["l_shoulder"]] - pts[:, J["r_shoulder"]], axis=1) / _torso_len(pts)
    ok = np.isfinite(r)
    if ok.sum() < 5:
        return np.full(len(r), np.nan)
    return np.clip(r / np.percentile(r[ok], 90), 0.0, 1.0)


@dataclass(frozen=True)
class Shape:
    name: str  # also the pseudo-limb and body-part name
    measure: Callable[[np.ndarray], np.ndarray]
    unit: str  # how values are printed
    clip: float  # values above this read the same (keeps the encoding below 180 degrees)
    gain: float  # degrees of "limb error" per unit of difference (sets the scoring tolerance)
    weight: float  # score weight (fixed: a held shape still has to match)
    minor: float  # difference worth mentioning in a moment
    major: float  # difference that is clearly a mistake
    words: Callable[[float], str]  # value -> plain words ("together", "side-on")
    fix: Callable[[float, float], str]  # (yours, reference) -> what to do, imperative

    def fmt(self, v: float) -> str:
        return f"{v:.0f}°" if self.unit == "deg" else f"{v:.2f} torso lengths" if self.unit == "torso" else f"{v:.0%}"


def _stance_words(v: float) -> str:
    return "together" if v < 10 else "slightly apart" if v < 22 else "apart" if v < 38 else "wide apart"


def _stance_fix(yours: float, ref: float) -> str:
    if yours > ref:
        return "Bring your feet together" if _stance_words(ref) == "together" else "Narrow your stance"
    return "Step your feet apart" if _stance_words(yours) == "together" else "Widen your stance"


def _hands_words(v: float) -> str:
    return "together" if v < 0.25 else "close" if v < 0.6 else "apart" if v < 1.2 else "wide apart"


def _hands_fix(yours: float, ref: float) -> str:
    if yours > ref:
        return "Bring your hands together" if _hands_words(ref) == "together" else "Keep your hands closer"
    return "Keep your hands apart" if _hands_words(yours) == "together" else "Open your hands wider"


def _facing_words(v: float) -> str:
    return "facing the camera" if v > 0.75 else "turned partly" if v > 0.45 else "side-on"


def _facing_fix(yours: float, ref: float) -> str:
    return "Turn to the side" if yours > ref else "Face the camera"


# Tolerances (scoring): a difference of 15/gain units is free, 45/gain scores zero (theta_free / theta_max).
SHAPES: dict[str, Shape] = {s.name: s for s in (
    # 5 deg of leg opening free, 15 deg zero: feet together vs slightly apart is already visible.
    Shape("stance", stance, "deg", 60.0, 3.0, 0.6, 10.0, 18.0, _stance_words, _stance_fix),
    # 0.15 torso lengths free, 0.45 zero: hands meeting vs a forearm apart.
    Shape("hands", hands, "torso", 1.5, 100.0, 0.4, 0.25, 0.4, _hands_words, _hands_fix),
    # 15% free, 45% zero: facing the camera vs turned well to the side.
    Shape("facing", facing, "pct", 1.0, 100.0, 0.4, 0.25, 0.4, _facing_words, _facing_fix),
)}


def encode(shape: Shape, pts: np.ndarray) -> np.ndarray:
    """(T, 2) unit vectors at gain x value, so the angle between two encodings = gain x difference."""
    phi = np.radians(np.clip(shape.measure(pts), 0.0, shape.clip) * shape.gain)
    return np.stack([np.cos(phi), np.sin(phi)], axis=1)
