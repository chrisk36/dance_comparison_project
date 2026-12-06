"""FastAPI server: upload a reference + comparison video, align, score, serve results and media.

Run:  .venv/bin/uvicorn server.app:app --reload --port 8000
The endpoints are defined below; the JSON they return is defined in dancecv/contract.py.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from dancecv import calibration
from dancecv.alignment.audio import align as align_videos
from dancecv.config import MAX_DANCERS, MAX_UPLOAD_MB, MAX_VIDEO_SECONDS, MIN_VIDEO_SECONDS, REPO_ROOT, Params
from dancecv.contract import Alignment, Dancers, FreestyleMarks, Seed, dancers_in, pair_key, save_alignment
from dancecv.pipeline import load_dancers, load_freestyle_marks, pair_dir, run_from_alignment

JOBS_DIR = REPO_ROOT / "outputs" / "jobs"


def load_env_file(path: Path) -> list[str]:
    """Read KEY=value lines (e.g. ANTHROPIC_API_KEY) from a git-ignored .env into the environment.

    Variables already set in the environment win. Runs at server start only, so tests never pick up
    real credentials. Returns the names set (never the values).
    """
    if not path.is_file():
        return []
    names = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024  # per video, uploaded or downloaded
MAX_ACTIVE_JOBS = 2  # jobs processed at the same time; the rest wait as "queued"
MAX_PENDING_JOBS = 8  # queued + processing; more are refused with 429
TIKTOK_HOSTS = {"www.tiktok.com", "tiktok.com", "vm.tiktok.com", "vt.tiktok.com"}

Status = Literal["queued", "downloading", "aligning", "pose", "scoring", "done", "error"]

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    load_env_file(REPO_ROOT / ".env")
    _recover_interrupted_jobs()
    yield


app = FastAPI(title="dance-cv", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------------------
# Job state: in memory, mirrored to <job>/status.json so it survives a server restart.
# --------------------------------------------------------------------------------------
class JobStatus(BaseModel):
    job_id: str
    status: Status = "queued"
    progress: float = 0.0
    detail: Optional[str] = None  # what is happening right now, in words ("Tracking your dance")
    error: Optional[str] = None
    updated: float = 0.0


_jobs: dict[str, JobStatus] = {}
_lock = threading.Lock()
_job_slots = threading.BoundedSemaphore(MAX_ACTIVE_JOBS)
_pending: set[str] = set()  # jobs reserved, queued or processing (not re-scores)

# pipeline stage -> (status, progress range). Ranges follow measured time (15 s clips, no debug video):
# matching + cutting clips ~15%, pose tracking ~75%, scoring a few percent.
_STAGES: dict[str, tuple[Status, float, float]] = {
    "align": ("aligning", 0.03, 0.18),
    "trim": ("aligning", 0.18, 0.18),
    "pose": ("pose", 0.18, 0.95),
    "scoring": ("scoring", 0.95, 0.99),
    "debug": ("scoring", 0.99, 0.995),
    "done": ("done", 1.0, 1.0),
}


def _detail(stage: str, frac: float) -> Optional[str]:
    if stage == "align":
        return "Matching the music" if frac < 0.1 else "Cutting the matching sections"
    if stage == "pose":
        return "Tracking the reference dancer" if frac < 0.5 else "Tracking your dance"
    return {"trim": "Cutting the matching sections", "scoring": "Comparing every frame",
            "debug": "Rendering the debug video"}.get(stage)


def _job_dir(job_id: str) -> Path:
    if not job_id.isalnum():  # ids are uuid hex; reject anything path-like
        raise HTTPException(404, "unknown job")
    return JOBS_DIR / job_id


def _pair_dir(job_id: str, pair: Optional[str] = None) -> Path:
    """The directory holding one dancer pairing's results ("<reference>-<comparison>", 0-based dancer
    numbers). No pair = the primary one, which lives in the job directory itself."""
    out = _job_dir(job_id)
    if pair is None:
        return out
    if not re.fullmatch(r"\d+-\d+", pair):
        raise HTTPException(422, "pair must look like 0-1 (reference dancer - comparison dancer)")
    dancers = load_dancers(out)
    if dancers is None:
        raise HTTPException(404, "this job has no dancer data")
    target = pair_dir(out, dancers.primary, pair)
    if not (target / "results.json").exists():
        raise HTTPException(404, f"pair {pair} has not been scored")
    return target


def _set(job_id: str, **fields) -> None:
    with _lock:
        js = _jobs.get(job_id) or JobStatus(job_id=job_id)
        js = js.model_copy(update={**fields, "updated": time.time()})
        _jobs[job_id] = js
        (JOBS_DIR / job_id / "status.json").write_text(js.model_dump_json())


def _get(job_id: str) -> JobStatus:
    with _lock:
        if job_id in _jobs:
            return _jobs[job_id]
    f = _job_dir(job_id) / "status.json"
    if not f.exists():
        raise HTTPException(404, "unknown job")
    return JobStatus.model_validate_json(f.read_text())


def _recover_interrupted_jobs() -> None:
    """On startup, settle jobs a previous server process left mid-way (their threads are gone)."""
    for f in JOBS_DIR.glob("*/status.json"):
        try:
            js = JobStatus.model_validate_json(f.read_text())
        except ValueError:
            continue
        if js.status in ("done", "error"):
            continue
        if (f.parent / "results.json").exists():  # an interrupted re-score: the last results are intact
            _set(js.job_id, status="done", progress=1.0, error=None)
        else:
            _set(js.job_id, status="error", error="The server restarted during processing. Please submit again.")


def _reserve(job_id: str) -> None:
    with _lock:
        if len(_pending) >= MAX_PENDING_JOBS:
            raise HTTPException(429, "The processing queue is full. Please try again shortly.")
        _pending.add(job_id)


def _release(job_id: str) -> None:
    with _lock:
        _pending.discard(job_id)


def _error_message(e: Exception) -> str:
    """ValueErrors carry messages written for users; anything else is an internal failure."""
    if isinstance(e, ValueError):
        return str(e)
    return f"Processing failed ({type(e).__name__}). Check the server logs and try another video."


def validate_tiktok_url(url: str) -> str:
    p = urlparse(url)
    if p.scheme != "https" or p.hostname not in TIKTOK_HOSTS or p.username or p.password or p.port not in (None, 443):
        raise ValueError("Use an HTTPS TikTok link, or upload the video file.")
    if not p.path or p.path == "/":
        raise ValueError("Paste a link to an individual TikTok video.")
    return url


def download_tiktok(url: str, dst: Path) -> Path:
    """Download one public TikTok video with yt-dlp (same limits as uploads)."""
    validate_tiktok_url(url)
    try:
        subprocess.run([sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-progress", "--no-warnings",
                        "--max-filesize", str(MAX_UPLOAD_BYTES), "--socket-timeout", "20", "--retries", "1",
                        "--match-filter", f"duration <= {MAX_VIDEO_SECONDS:g}", "-f", "b[ext=mp4]/b",
                        "-o", str(dst), "--", url], check=True, capture_output=True, timeout=150)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise ValueError("The TikTok video could not be downloaded. Download it yourself and upload the file.") from e
    if not dst.exists() or dst.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError(f"The TikTok video is unavailable or larger than {MAX_UPLOAD_MB} MB.")
    return dst


def _progress(job_id: str):
    def report(stage: str, frac: float) -> None:
        status, lo, hi = _STAGES.get(stage, ("scoring", 0.8, 0.99))
        _set(job_id, status=status, progress=round(lo + (hi - lo) * frac, 3), detail=_detail(stage, frac))
    return report


def _run_job(job_id: str, ref: Optional[Path], comp: Optional[Path], offset: Optional[float],
             alignment_path: Optional[Path], debug: bool, urls: Optional[dict[str, str]] = None,
             reference_dancers: int = 1, comparison_dancers: int = 1) -> None:
    out = JOBS_DIR / job_id
    try:
        with _job_slots:  # at most MAX_ACTIVE_JOBS run at once; the rest stay "queued"
            if urls:
                _set(job_id, status="downloading", progress=0.01, detail="Downloading from TikTok")
                if "reference" in urls:
                    ref = download_tiktok(urls["reference"], out / "reference.mp4")
                if "comparison" in urls:
                    comp = download_tiktok(urls["comparison"], out / "comparison.mp4")
            if alignment_path is None:
                report = _progress(job_id)
                report("align", 0.0)
                # a given offset skips audio matching
                align_videos(ref, comp, out, offset=offset, progress=lambda f: report("align", f))
                alignment_path = out / "alignment.json"
            extra = {}
            if reference_dancers > 1 or comparison_dancers > 1:
                extra = {"reference_dancers": reference_dancers, "comparison_dancers": comparison_dancers}
            run_from_alignment(alignment_path, out, Params(), debug=debug, progress=_progress(job_id), **extra)
            _set(job_id, status="done", progress=1.0, detail=None)
    except Exception as e:  # report any failure to the client
        traceback.print_exc()
        _set(job_id, status="error", error=_error_message(e))
    finally:
        _release(job_id)


def _start(job_id: str, **kwargs) -> dict:
    """Start a job reserved with _reserve(job_id)."""
    _set(job_id, status="queued", progress=0.0)
    threading.Thread(target=_run_job, args=(job_id,), kwargs=kwargs, daemon=True).start()
    return {"job_id": job_id}


async def _save_upload(upload: UploadFile, dst_stem: Path) -> Path:
    suffix = Path(upload.filename or "").suffix.lower() or ".mp4"
    dst = dst_stem.with_suffix(suffix)
    size = 0
    with open(dst, "wb") as f:
        while chunk := await upload.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"Each video must be under {MAX_UPLOAD_MB} MB.")
            f.write(chunk)
    if size == 0:
        raise HTTPException(422, f"The uploaded {dst_stem.name} file is empty.")
    return dst


# --------------------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------------------
@app.post("/api/jobs")
async def create_job(
    reference: Optional[UploadFile] = File(None),
    comparison: Optional[UploadFile] = File(None),
    reference_url: str = Form(""),
    comparison_url: str = Form(""),
    offset_seconds: Optional[float] = Form(None),
    debug: bool = Form(False),  # the debug video is for the CLI; the app never shows it (+~40% time)
    reference_dancers: int = Form(1),  # people to track in each video; every pairing is scored
    comparison_dancers: int = Form(1),
) -> dict:
    """Each video is either an uploaded file or a public TikTok link (downloaded by the job)."""
    for name, n in (("reference", reference_dancers), ("comparison", comparison_dancers)):
        if not 1 <= n <= MAX_DANCERS:
            raise HTTPException(422, f"The {name} video can have 1 to {MAX_DANCERS} dancers.")
    sources = {"reference": (reference, reference_url.strip()), "comparison": (comparison, comparison_url.strip())}
    for name, (upload, url) in sources.items():
        if bool(upload) == bool(url):
            raise HTTPException(422, f"Provide exactly one video file or TikTok link for the {name}.")
        if url:
            try:
                validate_tiktok_url(url)
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
    job_id = uuid.uuid4().hex
    _reserve(job_id)
    out = JOBS_DIR / job_id
    try:
        out.mkdir(parents=True)
        paths = {name: await _save_upload(upload, out / name) if upload else None
                 for name, (upload, _) in sources.items()}
    except BaseException:
        _release(job_id)
        shutil.rmtree(out, ignore_errors=True)
        raise
    urls = {name: url for name, (_, url) in sources.items() if url}
    return _start(job_id, ref=paths["reference"], comp=paths["comparison"], offset=offset_seconds,
                  alignment_path=None, debug=debug, urls=urls,
                  reference_dancers=reference_dancers, comparison_dancers=comparison_dancers)


class FromAlignment(BaseModel):
    alignment_path: str
    debug: bool = False


@app.post("/api/jobs/from-alignment")
def create_job_from_alignment(body: FromAlignment) -> dict:
    path = Path(body.alignment_path).resolve()
    if not path.is_file():
        raise HTTPException(400, f"alignment file not found: {path}")
    job_id = uuid.uuid4().hex
    _reserve(job_id)
    (JOBS_DIR / job_id).mkdir(parents=True)
    return _start(job_id, ref=None, comp=None, offset=None, alignment_path=path, debug=body.debug)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> JobStatus:
    return _get(job_id)


def _results(job_id: str, pair: Optional[str] = None) -> dict:
    f = _pair_dir(job_id, pair) / "results.json"
    if not f.exists():
        raise HTTPException(404, "results not ready")
    return json.loads(f.read_text())


@app.get("/api/limits")
def limits() -> dict:
    """Input limits, for the upload form."""
    return {"max_upload_mb": MAX_UPLOAD_MB, "min_video_seconds": MIN_VIDEO_SECONDS,
            "max_video_seconds": MAX_VIDEO_SECONDS, "max_dancers": MAX_DANCERS}


@app.get("/api/jobs/{job_id}/results")
def job_results(job_id: str, pair: Optional[str] = None) -> dict:
    res = _results(job_id, pair)
    # Results record the params they were scored with; fill any added since from today's defaults,
    # so the UI never needs its own copy of a default.
    res["params"] = {**Params().to_dict(), **res.get("params", {})}
    return res


@app.get("/api/jobs/{job_id}/media/{kind}")
def job_media(job_id: str, kind: Literal["reference", "comparison", "debug"],
              pair: Optional[str] = None) -> FileResponse:
    media = _results(job_id, pair)["media"]
    key = {"reference": "reference_trimmed", "comparison": "comparison_trimmed", "debug": "debug_video"}[kind]
    if not media.get(key):
        raise HTTPException(404, f"no {kind} media for this job")
    path = (_pair_dir(job_id, pair) / media[key]).resolve()
    if not path.is_file():
        raise HTTPException(404, f"{kind} media missing on disk")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/poses")
def job_poses(job_id: str, pair: Optional[str] = None) -> FileResponse:
    """Cleaned keypoints of both clips (poses.json) for the side-by-side pose views."""
    path = _pair_dir(job_id, pair) / "poses.json"
    if not path.is_file():
        raise HTTPException(404, "no pose data for this job (scored before poses.json existed)")
    return FileResponse(path, media_type="application/json")


# --------------------------------------------------------------------------------------
# Several dancers (dancecv/pipeline.py): who is in each video, and which reference dancer is
# matched with which comparison dancer. Each pairing has its own results, freestyle and coaching,
# selected with ?pair=<reference>-<comparison> on the job endpoints.
# --------------------------------------------------------------------------------------
@app.get("/api/jobs/{job_id}/dancers")
def job_dancers(job_id: str) -> Dancers:
    _results(job_id)
    dancers = load_dancers(_job_dir(job_id))
    if dancers is None:
        raise HTTPException(404, "this job has no dancer data (scored before several dancers were supported)")
    return dancers


@app.get("/api/jobs/{job_id}/dancer-poses")
def job_dancer_poses(job_id: str) -> FileResponse:
    """Keypoints of every tracked dancer in both clips (dancer_poses.json), for drawing everyone."""
    _results(job_id)
    path = _job_dir(job_id) / "dancer_poses.json"
    if not path.is_file():
        raise HTTPException(404, "no dancer poses for this job (one dancer per video, or scored earlier)")
    return FileResponse(path, media_type="application/json")


class PairRequest(BaseModel):
    reference: int  # 0-based dancer numbers
    comparison: int


def _score_new_pair(job_id: str, r: int, c: int) -> None:
    try:
        out = _job_dir(job_id)
        alignment = out / "alignment.json"
        if not alignment.exists():
            save_alignment(Alignment.model_validate(_results(job_id)["alignment"]), alignment)
        run_from_alignment(alignment, out, Params(), debug=False, progress=_progress(job_id), pairs=[(r, c)])
        _set(job_id, status="done", progress=1.0, detail=None)
    except Exception as e:  # report any failure to the client
        traceback.print_exc()
        _set(job_id, status="error", error=_error_message(e))


@app.post("/api/jobs/{job_id}/pairs")
def create_pair(job_id: str, body: PairRequest) -> dict:
    """Match a reference dancer with a comparison dancer and score them (poses are cached, so this takes
    seconds). Poll the job status, then read the results with ?pair=<key>."""
    dancers = job_dancers(job_id)
    if not (0 <= body.reference < len(dancers.reference.dancers)
            and 0 <= body.comparison < len(dancers.comparison.dancers)):
        raise HTTPException(422, "unknown dancer")
    key = pair_key(body.reference, body.comparison)
    if _get(job_id).status not in ("done", "error"):
        raise HTTPException(409, "the job is still being processed")
    if any(pair_key(p.reference, p.comparison) == key for p in dancers.pairs):
        return {"job_id": job_id, "pair": key, "started": False}  # already scored
    _set(job_id, status="scoring", progress=0.5, error=None)
    threading.Thread(target=_score_new_pair, args=(job_id, body.reference, body.comparison), daemon=True).start()
    return {"job_id": job_id, "pair": key, "started": True}


class SeedsRequest(BaseModel):
    """Clicks that pick the dancers of a video. Omit a video to leave it as it is; [] = automatic again."""

    reference: Optional[list[Seed]] = None
    comparison: Optional[list[Seed]] = None
    # How many dancers each video has (the most that can be clicked). Without clicks, a changed number
    # tracks that many people automatically. Omit to keep the current number.
    reference_dancers: Optional[int] = None
    comparison_dancers: Optional[int] = None


def _reseed(job_id: str, body: SeedsRequest) -> None:
    try:
        out = _job_dir(job_id)
        alignment = out / "alignment.json"
        if not alignment.exists():
            save_alignment(Alignment.model_validate(_results(job_id)["alignment"]), alignment)
        run_from_alignment(alignment, out, Params(), debug=False, progress=_progress(job_id),
                           reference_seeds=body.reference, comparison_seeds=body.comparison,
                           reference_dancers=body.reference_dancers, comparison_dancers=body.comparison_dancers)
        _set(job_id, status="done", progress=1.0, detail=None)
    except Exception as e:  # nothing was overwritten: the earlier results stay valid, so say what went wrong
        traceback.print_exc()
        _set(job_id, status="done", progress=1.0, detail=None, error=_error_message(e))


@app.put("/api/jobs/{job_id}/seeds")
def put_seeds(job_id: str, body: SeedsRequest) -> dict:
    """Match up the dancers: set how many each video has and/or click on them. Tracking restarts from the clicks (or, with only a changed count, automatically; poses are detected once and
    cached, so this takes seconds) and every pairing is re-scored. Poll the job status; if it finishes
    "done" with an `error`, the clicks were not usable and the earlier results are unchanged."""
    res = _results(job_id)
    if all(x is None for x in (body.reference, body.comparison, body.reference_dancers, body.comparison_dancers)):
        raise HTTPException(422, "Give clicks or a dancer count for the reference and/or the comparison video.")
    if _get(job_id).status not in ("done", "error"):
        raise HTTPException(409, "the job is still being processed")
    duration = len(res["frames"]["t"]) / res["fps"]
    dancers = load_dancers(_job_dir(job_id))
    for name, seeds in (("reference", body.reference), ("comparison", body.comparison)):
        # Clicking is limited to the number of dancers set for the video: the one in this request, else the current
        # one (1 for jobs from before dancer counts existed).
        asked = getattr(body, f"{name}_dancers")
        if asked is not None and not 1 <= asked <= MAX_DANCERS:
            raise HTTPException(422, f"The {name} video can have 1 to {MAX_DANCERS} dancers.")
        limit = asked or (getattr(dancers, name).max_people if dancers else 1)
        if seeds and dancers_in(seeds) > limit:
            raise HTTPException(422, f"You said the {name} video has {limit} dancer{'s' if limit > 1 else ''}: "
                                     f"click at most {limit}.")
        if seeds and len(seeds) % dancers_in(seeds):
            raise HTTPException(422, f"Click the same dancers at every moment you add in the {name} video.")
        if any(sd.time > duration + 1e-6 for sd in seeds or []):
            raise HTTPException(422, f"A click is past the end of the clip ({duration:.1f} s).")
    _set(job_id, status="pose", progress=0.5, error=None, detail="Following the dancers you picked")
    threading.Thread(target=_reseed, args=(job_id, body), daemon=True).start()
    return {"job_id": job_id}


# --------------------------------------------------------------------------------------
# Calibration: score bands fitted from human ratings (calibrate.py; see dancecv/calibration.py)
# --------------------------------------------------------------------------------------
@app.get("/api/calibration")
def get_calibration() -> dict:
    """Fitted score bands (or provisional defaults) plus the rating guidelines."""
    return {**calibration.load_thresholds(), "guidelines": calibration.GUIDELINES,
            "labels": list(calibration.LABELS)}


# --------------------------------------------------------------------------------------
# Freestyle sections (see dancecv/freestyle.py): mark / un-mark, then re-score the job.
# Poses are cached, so a re-score takes a second or two.
# --------------------------------------------------------------------------------------
@app.get("/api/jobs/{job_id}/freestyle")
def get_freestyle(job_id: str, pair: Optional[str] = None) -> FreestyleMarks:
    _results(job_id, pair)
    return load_freestyle_marks(_pair_dir(job_id, pair))


def _rescore(job_id: str, pair: Optional[str] = None) -> None:
    out = _job_dir(job_id)
    try:
        alignment = out / "alignment.json"
        if not alignment.exists():  # jobs created from an external alignment.json
            save_alignment(Alignment.model_validate(_results(job_id)["alignment"]), alignment)
        extra = {"pairs": [tuple(map(int, pair.split("-")))]} if pair else {}
        run_from_alignment(alignment, out, Params(), debug=False, progress=_progress(job_id), **extra)
        _set(job_id, status="done", progress=1.0)
    except Exception as e:  # report any failure to the client
        traceback.print_exc()
        _set(job_id, status="error", error=_error_message(e))


@app.put("/api/jobs/{job_id}/freestyle")
def put_freestyle(job_id: str, marks: FreestyleMarks, pair: Optional[str] = None) -> dict:
    """Save freestyle marks for this job and re-score it in the background (poll the job status)."""
    res = _results(job_id, pair)
    if _get(job_id).status not in ("done", "error"):
        raise HTTPException(409, "the job is still being processed")
    duration = len(res["frames"]["t"]) / res["fps"]
    for sp in [*marks.marked, *marks.rejected_auto]:
        if not (0 <= sp.start < sp.end <= duration + 1e-6):
            raise HTTPException(422, f"span {sp.start}-{sp.end} s is outside the clip (0-{duration:.2f} s)")
    (_pair_dir(job_id, pair) / "freestyle.json").write_text(marks.model_dump_json(indent=2))
    _set(job_id, status="scoring", progress=0.8, error=None)
    threading.Thread(target=_rescore, args=(job_id, pair), daemon=True).start()
    return {"job_id": job_id}


# --------------------------------------------------------------------------------------
# Stage VI coaching (dancecv/coach.py): grounded advice from the measured facts.
# Generated on request (it may call the Claude API) and cached in <job>/coaching.json.
# --------------------------------------------------------------------------------------
_coaching_running: set[str] = set()
_coaching_errors: dict[str, str] = {}


def _coach_key(job_id: str, pair: Optional[str]) -> str:
    return f"{job_id}:{pair}" if pair else job_id


def _pairing(job_id: str, pair: Optional[str]):
    """Which dancers a pair's coaching is about; None when each video has one dancer (or for older jobs)."""
    from dancecv.coach import Pairing

    dancers = load_dancers(_job_dir(job_id))
    if dancers is None:
        return None
    r, c = map(int, (pair or dancers.primary).split("-"))
    return Pairing(reference=r + 1, comparison=c + 1, n_reference=len(dancers.reference.dancers),
                   n_comparison=len(dancers.comparison.dancers))


def _coaching_inputs(job_id: str, pair: Optional[str] = None):
    from dancecv.contract import Results

    results = Results.model_validate(_results(job_id, pair))
    poses_file = _pair_dir(job_id, pair) / "poses.json"
    if not poses_file.is_file():
        raise HTTPException(409, "this job has no pose data; run the comparison again to get coaching")
    return results, json.loads(poses_file.read_text())


def _run_coaching(job_id: str, pair: Optional[str] = None) -> None:
    from dancecv.coach import coach

    try:
        results, poses = _coaching_inputs(job_id, pair)
        c = coach(results, poses, pairing=_pairing(job_id, pair))
        out = _pair_dir(job_id, pair) / "coaching.json"
        tmp = out.with_suffix(".tmp")
        tmp.write_text(c.model_dump_json(indent=2))
        tmp.replace(out)
    except Exception as e:  # report any failure to the client
        traceback.print_exc()
        _coaching_errors[_coach_key(job_id, pair)] = f"{type(e).__name__}: {e}"
    finally:
        with _lock:
            _coaching_running.discard(_coach_key(job_id, pair))


@app.get("/api/jobs/{job_id}/coaching")
def get_coaching(job_id: str, pair: Optional[str] = None) -> dict:
    """{status: none | running | done | error, coaching?, stale?, error?}"""
    from dancecv.coach import facts_hash
    from dancecv.facts import build as build_facts

    key = _coach_key(job_id, pair)
    with _lock:
        running = key in _coaching_running
    if running:
        return {"status": "running"}
    if key in _coaching_errors:
        return {"status": "error", "error": _coaching_errors[key]}
    f = _pair_dir(job_id, pair) / "coaching.json"
    if not f.is_file():
        _results(job_id, pair)  # 404 for unknown jobs
        return {"status": "none"}
    coaching = json.loads(f.read_text())
    results, poses = _coaching_inputs(job_id, pair)
    # Stale when the job was re-scored since (e.g. freestyle changes): the facts no longer match.
    stale = coaching.get("facts_hash") != facts_hash(build_facts(results, poses))
    return {"status": "done", "coaching": coaching, "stale": stale}


class CoachingRequest(BaseModel):
    force: bool = False  # regenerate even if cached coaching is up to date


@app.post("/api/jobs/{job_id}/coaching")
def create_coaching(job_id: str, body: CoachingRequest = CoachingRequest(), pair: Optional[str] = None) -> dict:
    """Generate coaching in the background; poll GET until status is done."""
    _coaching_inputs(job_id, pair)  # 404 / 409 early
    key = _coach_key(job_id, pair)
    if _get(job_id).status not in ("done", "error"):
        raise HTTPException(409, "the job is still being processed")
    if not body.force:
        current = get_coaching(job_id, pair)
        if current["status"] in ("running",) or (current["status"] == "done" and not current["stale"]):
            return {"status": current["status"]}
    with _lock:
        if key in _coaching_running:
            return {"status": "running"}
        _coaching_running.add(key)
        _coaching_errors.pop(key, None)
    threading.Thread(target=_run_coaching, args=(job_id, pair), daemon=True).start()
    return {"status": "running"}


class ChatRequest(BaseModel):
    messages: list[dict]  # [{role: user | assistant, text}], ending with the dancer's question
    time: Optional[float] = None  # playhead, in trimmed-clip seconds
    moment: Optional[int] = None  # selected flagged moment (1-based)


@app.post("/api/jobs/{job_id}/chat")
def coach_chat(job_id: str, body: ChatRequest, pair: Optional[str] = None) -> dict:
    """Ask the coach a question about what the dancer is looking at. Answers from the measured facts."""
    from dancecv.coach import ChatTurn, chat

    results, poses = _coaching_inputs(job_id, pair)  # 404 / 409 early
    try:
        history = [ChatTurn.model_validate(m) for m in body.messages]
        return chat(results, poses, history, time=body.time, moment=body.moment,
                    pairing=_pairing(job_id, pair)).model_dump()
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
