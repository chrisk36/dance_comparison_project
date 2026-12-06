"""Pose extraction with MediaPipe PoseLandmarker (VIDEO mode), cached per video file."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from dancecv.config import CACHE_DIR, MAX_DANCERS, MODELS_DIR
from dancecv.contract import SEED_MOMENT_S, Seed, dancers_in
from dancecv.video_io import iter_frames, probe

N_LANDMARKS = 33
CACHE_VERSION = 1
MAX_DETECTIONS = MAX_DANCERS + 2  # poses detected per frame when several people are tracked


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


def click_distance(kp: np.ndarray, xy: np.ndarray) -> float:
    """Pixels from a click to the nearest confident keypoint of one detection (inf if none)."""
    ok = np.isfinite(kp[:, 0]) & (kp[:, 2] >= 0.3)
    return float(np.linalg.norm(kp[ok, :2] - xy, axis=1).min()) if ok.any() else float("inf")


def follow_seeds(centroids: list[list[Optional[np.ndarray]]], start_frame: int,
                 start: dict[int, tuple[int, np.ndarray]], max_dist: float, max_gap: int,
                 lo: int = 0, hi: Optional[int] = None) -> list[list[Optional[int]]]:
    """Follow the clicked dancers forwards and backwards from the frame they were clicked in.

    start: dancer -> (detection index in start_frame, its position); it should include the people who
    were not clicked too (under numbers the caller never outputs): they are followed like everyone
    else, so that when a clicked dancer is missed for a moment, the person standing next to them is
    not mistaken for them. People who appear later are followed from where they appear.
    Each frame, every followed person takes the nearest unclaimed detection within reach of where they
    were last seen; the reach grows (up to 2x) the longer they have been missing, and nobody is given
    up, so a dancer is picked up again on return.
    Only frames lo..hi-1 are followed (default: all). Returns per frame the number of each detection's person.
    """
    ids: list[list[Optional[int]]] = [[None] * len(d) for d in centroids]
    for k, (d, _) in start.items():
        ids[start_frame][d] = k
    first_new = max(start, default=-1) + 1
    hi = len(centroids) if hi is None else hi
    for frames in (range(start_frame + 1, hi), range(start_frame - 1, lo - 1, -1)):
        last = {k: (pos, start_frame) for k, (_, pos) in start.items()}
        next_id = first_new
        for t in frames:
            dets = centroids[t]
            cand = []
            for k, (pos, seen) in last.items():
                reach = max_dist * min(2.0, 1.0 + abs(t - seen) / max_gap)
                for d, c in enumerate(dets):
                    if c is not None:
                        dist = float(np.linalg.norm(c - pos))
                        if dist <= reach:
                            # A person seen a moment ago has the stronger claim: stale tracks look farther away.
                            cand.append((dist * (1.0 + abs(t - seen) / max_gap), d, k))
            used_d, used_k = set(), set()
            for _, d, k in sorted(cand, key=lambda x: x[0]):
                if d in used_d or k in used_k:
                    continue
                used_d.add(d)
                used_k.add(k)
                ids[t][d] = k
                last[k] = (dets[d], t)
            for d, c in enumerate(dets):  # someone nobody was following: follow them too
                if c is not None and d not in used_d:
                    ids[t][d] = next_id
                    last[next_id] = (c, t)
                    next_id += 1
    return ids


def _build_tracks(dets: list[list[tuple[np.ndarray, np.ndarray]]], width: int, height: int, max_people: int,
                  fps: float, seeds: Optional[list[Seed]] = None, times: Optional[np.ndarray] = None,
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame detections [(kp, world)] -> (T, P, 33, 3) arrays, one column per tracked person.

    Without seeds: the `max_people` people seen most, ordered left to right. With seeds (clicks): one
    column per seed, in click order, following only the clicked people.
    """
    T = len(dets)
    cents = [[torso_centre(kp) for kp, _ in frame] for frame in dets]
    max_dist, max_gap = 0.2 * max(width, height), max(1, int(round(fps)))
    if seeds:
        scale = np.array([width, height])
        K = dancers_in(seeds)
        if len(seeds) % K:
            raise ValueError("Click the same dancers, in the same order, at every moment you add.")
        groups = sorted((seeds[g:g + K] for g in range(0, len(seeds), K)), key=lambda grp: grp[0].time)
        if any(abs(sd.time - grp[0].time) > SEED_MOMENT_S for grp in groups for sd in grp):
            raise ValueError("Click all the dancers at one moment before moving on to another.")
        tt = np.asarray(times) if times is not None else np.zeros(1)
        centres = [int(np.argmin(np.abs(tt - grp[0].time))) for grp in groups]
        # Each stretch of the video is followed from the clicks nearest to it (so drift cannot build up).
        edges = [0] + [(a + b) // 2 + 1 for a, b in zip(centres, centres[1:])] + [T]

        def anchor(grp: list[Seed], t0: int) -> tuple[Optional[dict[int, tuple[int, np.ndarray]]], int]:
            """Match every click to a detection in frame t0 (nearest keypoint, within reach): (start, -1), or
            (None, the first click nobody was found for)."""
            start: dict[int, tuple[int, np.ndarray]] = {}
            taken: set[int] = set()
            for k, seed in enumerate(grp):
                xy = np.array([seed.x, seed.y]) * scale
                near = sorted((click_distance(kp, xy), d) for d, (kp, _) in enumerate(dets[t0]) if d not in taken)
                if not near or near[0][0] > 0.15 * max(width, height) or cents[t0][near[0][1]] is None:
                    return None, k
                taken.add(near[0][1])
                start[k] = (near[0][1], cents[t0][near[0][1]])
            for d, c in enumerate(cents[t0]):  # everyone else in view: followed, never output
                if d not in taken and c is not None:
                    start[len(start)] = (d, c)
            return start, -1

        ids: list[list[Optional[int]]] = [[None] * len(d) for d in dets]
        reach = max(1, int(round(0.7 * fps)))
        for g, grp in enumerate(groups):
            lo, hi = edges[g], edges[g + 1]
            # The detector misses people in some frames, so a click may land on someone who is not detected in
            # exactly that frame: use the closest frame (within ~0.7 s) where every clicked person is found.
            start, missing = None, 0
            for off in sorted(range(-reach, reach + 1), key=abs):
                if lo <= centres[g] + off < hi:
                    start, failed = anchor(grp, centres[g] + off)
                    if start is not None:
                        t0 = centres[g] + off
                        break
                    if off == 0:
                        missing = failed
            if start is None:
                raise ValueError(f"No one was found where you clicked for dancer {missing + 1}. Pause on a moment "
                                 "when every dancer is fully in view and click on the person.")
            part = follow_seeds(cents, t0, start, max_dist, max_gap, lo, hi)
            for t in range(lo, hi):
                ids[t] = part[t]
        keep = list(range(K))
    else:
        ids = assign_tracks(cents, max_dist=max_dist, max_gap=max_gap)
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


def detect_poses(video: str | Path, model: str = "full", use_cache: bool = True,
                 progress: Optional[Callable[[float], None]] = None) -> PoseSeq:
    """Every person MediaPipe finds in every frame (up to MAX_DETECTIONS), with no identity: column d of
    frame t is just "a detection". Cached by file content + model, so tracking can be redone cheaply."""
    import cv2
    import mediapipe as mp

    video = Path(video)
    cache = CACHE_DIR / f"{_file_hash(video)}_{model}_mp{mp.__version__}_v{CACHE_VERSION}_det{MAX_DETECTIONS}.npz"
    if use_cache and cache.exists():
        return PoseSeq.load(cache)
    info = probe(video)
    n_est = max(1, int(round(info.duration * info.fps)))
    ts, kps, worlds = [], [], []
    with _make_landmarker(model, num_poses=MAX_DETECTIONS) as landmarker:
        for idx, t, frame in iter_frames(video):
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect(image)
            kp = np.full((MAX_DETECTIONS, N_LANDMARKS, 3), np.nan, dtype=np.float32)
            world = np.full_like(kp, np.nan)
            for d, (pl, wl) in enumerate(zip(res.pose_landmarks or [], res.pose_world_landmarks or [])):
                kp[d] = [(lm.x * w, lm.y * h, lm.visibility) for lm in pl]
                world[d] = [(lm.x, lm.y, lm.z) for lm in wl]
            ts.append(t)
            kps.append(kp)
            worlds.append(world)
            if progress and idx % 15 == 0:
                progress(min(1.0, idx / n_est))
    seq = PoseSeq(t=np.asarray(ts, dtype=np.float64), kp=np.stack(kps), world=np.stack(worlds),
                  width=info.width, height=info.height, fps=info.fps)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    seq.save(cache)
    if progress:
        progress(1.0)
    return seq


def drop_duplicates(frame: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """MediaPipe sometimes reports one person twice (two overlapping skeletons). Of detections whose torsos
    are almost on top of each other, keep the most confident one."""
    def torso_len(kp: np.ndarray) -> float:
        sh, hip = kp[[11, 12], :2], kp[[23, 24], :2]
        return float(np.linalg.norm(sh.mean(0) - hip.mean(0))) if np.isfinite(sh).all() and np.isfinite(hip).all() else 0.0

    conf = [float(np.nanmean(kp[:, 2])) for kp, _ in frame]
    kept: list[int] = []
    for i in sorted(range(len(frame)), key=lambda i: -conf[i]):
        ci = torso_centre(frame[i][0])
        dup = False
        for j in kept:
            cj = torso_centre(frame[j][0])
            if ci is not None and cj is not None and np.linalg.norm(ci - cj) < 0.35 * max(torso_len(frame[j][0]), 1.0):
                dup = True
                break
        if not dup:
            kept.append(i)
    return [frame[i] for i in sorted(kept)]


def track_poses(det: PoseSeq, max_people: int, seeds: Optional[list[Seed]] = None) -> PoseSeq:
    """Detections -> people. Without seeds the `max_people` people seen most, left to right; with
    seeds, exactly the clicked people, numbered in click order."""
    dets = [drop_duplicates([(det.kp[t, d], det.world[t, d]) for d in range(det.kp.shape[1])
                             if np.isfinite(det.kp[t, d, :, 0]).any()])
            for t in range(len(det))]
    kp, world = _build_tracks(dets, det.width, det.height, max_people, det.fps, seeds, det.t)
    return PoseSeq(t=det.t, kp=kp, world=world, width=det.width, height=det.height, fps=det.fps)


def extract_poses(video: str | Path, model: str = "full", use_cache: bool = True,
                  progress: Optional[Callable[[float], None]] = None, max_people: int = 1,
                  seeds: Optional[list[Seed]] = None) -> PoseSeq:
    """Run pose estimation on every frame of `video` (cached by file content + model).

    One person: MediaPipe's temporal tracker. Several (max_people > 1) or seeds (clicks on the
    dancers): detect everyone per frame, then track; see track_poses and PoseSeq for the columns.
    """
    if max_people > 1 or seeds:
        return track_poses(detect_poses(video, model, use_cache, progress), dancers_in(seeds) if seeds else max_people, seeds)

    import cv2
    import mediapipe as mp

    video = Path(video)
    cache = CACHE_DIR / f"{_file_hash(video)}_{model}_mp{mp.__version__}_v{CACHE_VERSION}.npz"
    if use_cache and cache.exists():
        return PoseSeq.load(cache)

    info = probe(video)
    n_est = max(1, int(round(info.duration * info.fps)))
    ts, kps, worlds = [], [], []
    last_ms = -1
    with _make_landmarker(model, num_poses=1) as landmarker:
        for idx, t, frame in iter_frames(video):
            h, w = frame.shape[:2]
            ms = max(int(round(t * 1000)), last_ms + 1)  # VIDEO mode needs strictly increasing ms
            last_ms = ms
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(image, ms)

            kp = np.full((1, N_LANDMARKS, 3), np.nan, dtype=np.float32)
            world = np.full((1, N_LANDMARKS, 3), np.nan, dtype=np.float32)
            if res.pose_landmarks:
                # Image-normalised x/y are relative to width/height separately; convert to pixels
                # so geometry is isotropic regardless of aspect ratio.
                kp[0] = [(lm.x * w, lm.y * h, lm.visibility) for lm in res.pose_landmarks[0]]
                world[0] = [(lm.x, lm.y, lm.z) for lm in res.pose_world_landmarks[0]]
            ts.append(t)
            kps.append(kp)
            worlds.append(world)
            if progress and idx % 15 == 0:
                progress(min(1.0, idx / n_est))

    seq = PoseSeq(t=np.asarray(ts, dtype=np.float64), kp=np.stack(kps), world=np.stack(worlds),
                  width=info.width, height=info.height, fps=info.fps)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    seq.save(cache)
    if progress:
        progress(1.0)
    return seq
