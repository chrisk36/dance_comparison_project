"""Pose extraction with MediaPipe PoseLandmarker (VIDEO mode), cached per video file."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from dancecv.config import CACHE_DIR, MODELS_DIR
from dancecv.video_io import iter_frames, probe

N_LANDMARKS = 33
CACHE_VERSION = 1


@dataclass
class PoseSeq:
    """Per-frame poses of one video.

    kp:    (T, P, 33, 3) = x_px, y_px, visibility; NaN where no pose was detected.
    world: (T, P, 33, 3) = MediaPipe world landmarks in metres (hip-centred); NaN if missing.
    P is the number of tracked people: 1 unless extract_poses(max_people > 1); in that case the
    columns are ordered left to right (by where each dancer mostly stands) and stay the same person
    through the video.
    """

    t: np.ndarray
    kp: np.ndarray
    world: np.ndarray
    width: int
    height: int
    fps: float

    def __len__(self) -> int:
        return len(self.t)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, t=self.t, kp=self.kp, world=self.world,
                            meta=np.array([self.width, self.height, self.fps, CACHE_VERSION]))

    @classmethod
    def load(cls, path: Path) -> "PoseSeq":
        d = np.load(path)
        w, h, fps, _ = d["meta"]
        return cls(t=d["t"], kp=d["kp"], world=d["world"], width=int(w), height=int(h), fps=float(fps))


def _file_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _make_landmarker(model: str, num_poses: int = 1):
    """VIDEO mode (temporal tracking) for one dancer. With several, IMAGE mode: VIDEO mode's tracker latches
    onto one person and often stops detecting the others (measured: the main dancer found in 39 of 151
    frames vs 131 per-frame), so each frame is detected afresh and identities are assigned by us."""
    from mediapipe.tasks.python import BaseOptions, vision

    model_path = MODELS_DIR / f"pose_landmarker_{model}.task"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} missing; run scripts/download_models.sh {model}")
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO if num_poses == 1 else vision.RunningMode.IMAGE,
        num_poses=num_poses,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def torso_centre(kp: np.ndarray) -> Optional[np.ndarray]:
    """(33, 3) pixel keypoints -> torso centre (mean of confident shoulders/hips), or None."""
    pts = kp[[11, 12, 23, 24]]
    ok = np.isfinite(pts[:, 0]) & (pts[:, 2] >= 0.3)
    return pts[ok, :2].mean(axis=0) if ok.any() else None


def assign_tracks(centroids: list[list[Optional[np.ndarray]]], max_dist: float, max_gap: int,
                  ) -> list[list[Optional[int]]]:
    """Give each frame's detections a stable person id.

    centroids[t][d] is detection d's position in frame t. Greedy nearest-neighbour matching against
    each track's last position; a track that was unseen for more than `max_gap` frames is retired.
    Returns, per frame, the track id of every detection (None if it had no position).
    """
    tracks: dict[int, tuple[np.ndarray, int]] = {}  # id -> (last position, last frame seen)
    out: list[list[Optional[int]]] = []
    next_id = 0
    for t, dets in enumerate(centroids):
        for tid in [i for i, (_, seen) in tracks.items() if t - seen > max_gap]:
            del tracks[tid]
        pairs = sorted(((float(np.linalg.norm(c - tracks[i][0])), d, i)
                        for d, c in enumerate(dets) if c is not None for i in tracks), key=lambda x: x[0])
        ids: list[Optional[int]] = [None] * len(dets)
        used: set[int] = set()
        for dist, d, i in pairs:
            if dist > max_dist or ids[d] is not None or i in used:
                continue
            ids[d] = i
            used.add(i)
        for d, c in enumerate(dets):
            if c is not None and ids[d] is None:
                ids[d] = next_id
                next_id += 1
        for d, c in enumerate(dets):
            if c is not None:
                tracks[ids[d]] = (c, t)
        out.append(ids)
    return out


def _build_tracks(dets: list[list[tuple[np.ndarray, np.ndarray]]], width: int, height: int, max_people: int,
                  fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame detections [(kp, world)] -> (T, P, 33, 3) arrays of the `max_people` people seen most."""
    cents = [[torso_centre(kp) for kp, _ in frame] for frame in dets]
    ids = assign_tracks(cents, max_dist=0.2 * max(width, height), max_gap=max(1, int(round(fps))))
    T = len(dets)
    seen: dict[int, list[int]] = {}
    for t, frame_ids in enumerate(ids):
        for tid in frame_ids:
            if tid is not None:
                seen.setdefault(tid, []).append(t)
    # Keep the people present for a meaningful share of the video (passers-by and false detections go).
    keep = sorted((tid for tid, ts in seen.items() if len(ts) >= max(5, 0.1 * T)), key=lambda i: -len(seen[i]))
    keep = keep[:max_people]
    def mean_x(tid: int) -> float:
        xs = [cents[t][d][0] for t in seen[tid] for d, i in enumerate(ids[t]) if i == tid]
        return float(np.median(xs))
    keep.sort(key=mean_x)  # left to right
    kp = np.full((T, max(1, len(keep)), N_LANDMARKS, 3), np.nan, dtype=np.float32)
    world = np.full_like(kp, np.nan)
    col = {tid: p for p, tid in enumerate(keep)}
    for t, frame_ids in enumerate(ids):
        for d, tid in enumerate(frame_ids):
            if tid in col:
                kp[t, col[tid]], world[t, col[tid]] = dets[t][d]
    return kp, world


def extract_poses(video: str | Path, model: str = "full", use_cache: bool = True,
                  progress: Optional[Callable[[float], None]] = None, max_people: int = 1) -> PoseSeq:
    """Run pose estimation on every frame of `video` (cached by file content + model + max_people).

    max_people > 1 tracks several dancers; see PoseSeq for the column order.
    """
    import cv2
    import mediapipe as mp

    video = Path(video)
    multi = f"_n{max_people}" if max_people > 1 else ""
    cache = CACHE_DIR / f"{_file_hash(video)}_{model}_mp{mp.__version__}_v{CACHE_VERSION}{multi}.npz"
    if use_cache and cache.exists():
        return PoseSeq.load(cache)

    info = probe(video)
    n_est = max(1, int(round(info.duration * info.fps)))
    ts, kps, worlds, dets = [], [], [], []
    last_ms = -1
    # Detect a few more people than asked for: extra detections are filtered by how long they stay.
    with _make_landmarker(model, num_poses=max_people if max_people == 1 else max_people + 2) as landmarker:
        for idx, t, frame in iter_frames(video):
            h, w = frame.shape[:2]
            ms = max(int(round(t * 1000)), last_ms + 1)  # VIDEO mode needs strictly increasing ms
            last_ms = ms
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(image, ms) if max_people == 1 else landmarker.detect(image)

            # Image-normalised x/y are relative to width/height separately; convert to pixels
            # so geometry is isotropic regardless of aspect ratio.
            frame_dets = [(np.array([(lm.x * w, lm.y * h, lm.visibility) for lm in pl], dtype=np.float32),
                           np.array([(lm.x, lm.y, lm.z) for lm in wl], dtype=np.float32))
                          for pl, wl in zip(res.pose_landmarks or [], res.pose_world_landmarks or [])]
            ts.append(t)
            dets.append(frame_dets)
            if progress and idx % 15 == 0:
                progress(min(1.0, idx / n_est))

    if max_people == 1:
        kp = np.full((len(dets), 1, N_LANDMARKS, 3), np.nan, dtype=np.float32)
        world = np.full_like(kp, np.nan)
        for t, frame_dets in enumerate(dets):
            if frame_dets:
                kp[t, 0], world[t, 0] = frame_dets[0]
    else:
        kp, world = _build_tracks(dets, info.width, info.height, max_people, info.fps)

    seq = PoseSeq(t=np.asarray(ts, dtype=np.float64), kp=kp, world=world,
                  width=info.width, height=info.height, fps=info.fps)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    seq.save(cache)
    if progress:
        progress(1.0)
    return seq
