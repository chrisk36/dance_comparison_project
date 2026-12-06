"""Video/audio helpers built on ffprobe/ffmpeg and OpenCV. Every ffmpeg/ffprobe call goes through run()."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import time
from typing import Callable, Iterator

import numpy as np

TARGET_FPS = 30.0


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    duration: float  # of the video stream (container duration if the stream has none)
    has_audio: bool
    video_start: float = 0.0  # stream start timestamps: audio may start before/after the video
    audio_start: float = 0.0


class MediaError(ValueError):
    """ffmpeg/ffprobe could not process a file. The message is user-facing; the cause has the details."""


def run(cmd: list[str], timeout: float = 240) -> bytes:
    """Run ffmpeg/ffprobe and return stdout."""
    try:
        return subprocess.run(cmd, check=True, capture_output=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired as e:
        raise MediaError("Media processing timed out.") from e
    except subprocess.CalledProcessError as e:
        detail = RuntimeError(f"{' '.join(cmd)}\n{e.stderr.decode(errors='replace')[-2000:]}")
        raise MediaError("Unable to decode or export this media. Use a playable MP4 with audio.") from detail


def run_with_progress(cmd: list[str], duration_s: float, on_progress: Callable[[float], None],
                      timeout: float = 240) -> None:
    """Run an ffmpeg command like run(), reporting the fraction of `duration_s` written so far."""
    cmd = [cmd[0], "-progress", "pipe:1", "-nostats", *cmd[1:]]
    deadline = time.monotonic() + timeout
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for line in proc.stdout:  # "key=value" blocks, about twice a second
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.isdigit() and duration_s > 0:
                on_progress(min(1.0, int(value) / 1e6 / duration_s))
            if time.monotonic() > deadline:
                proc.kill()
                raise MediaError("Media processing timed out.")
        stderr = proc.stderr.read()
        if proc.wait() != 0:
            detail = RuntimeError(f"{' '.join(cmd)}\n{stderr[-2000:]}")
            raise MediaError("Unable to decode or export this media. Use a playable MP4 with audio.") from detail
    finally:
        if proc.poll() is None:
            proc.kill()
    on_progress(1.0)


def probe(path: str | Path) -> VideoInfo:
    info = json.loads(run(["ffprobe", "-v", "error", "-print_format", "json",
                           "-show_format", "-show_streams", str(path)]))
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if video is None:
        raise MediaError("This file has no video stream.")
    rate = video.get("avg_frame_rate", "0/1")
    fps = float(Fraction(rate)) if rate not in ("0/0", "0/1") else 0.0
    if fps <= 0:
        fps = float(Fraction(video["r_frame_rate"]))
    w, h = int(video["width"]), int(video["height"])
    # Phone videos may carry a rotation; OpenCV applies it on decode, so report display size.
    rotation = 0
    for sd in video.get("side_data_list", []):
        rotation = int(sd.get("rotation", rotation))
    if abs(rotation) % 180 == 90:
        w, h = h, w
    return VideoInfo(
        path=str(path),
        width=w,
        height=h,
        fps=fps,
        duration=float(video.get("duration") or info["format"].get("duration", 0)),
        has_audio=audio is not None,
        video_start=float(video.get("start_time", 0)),
        audio_start=float(audio.get("start_time", 0)) if audio else 0.0,
    )


def hflip_video(src: str | Path, dst: str | Path) -> None:
    """Horizontally mirrored copy of a video (audio untouched)."""
    run([
        "ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", "hflip",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", str(dst),
    ])


def iter_frames(path: str | Path) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, timestamp_seconds, bgr_frame) using decoder timestamps."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            # Some backends report 0 for every frame; fall back to index / fps.
            t = t_ms / 1000.0 if (t_ms > 0 or idx == 0) else idx / fps
            yield idx, t, frame
            idx += 1
    finally:
        cap.release()
