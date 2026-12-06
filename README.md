# Dance Sync

Compare a dance video against a reference: the app aligns the two by their music, tracks both dancers' poses, scores how closely the moves match, explains the score, and gives coaching on what to fix.

**Stack:** React + TypeScript + Vite (frontend), FastAPI (server), Python pipeline with NumPy/SciPy, MediaPipe and FFmpeg, Claude API for coaching.

## Setup

Needs Python 3.12+, Node 22+, and FFmpeg (`brew install python node ffmpeg` on macOS).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
scripts/download_models.sh            # MediaPipe pose models -> models/
(cd frontend && npm ci)
```

## Run

Two terminals:

```bash
.venv/bin/uvicorn server.app:app --reload --port 8000   # API
(cd frontend && npm run dev)                            # UI on http://localhost:5173 (proxies /api to :8000)
```

Coaching uses Claude when `ANTHROPIC_API_KEY` is set (in the server's environment, or as `ANTHROPIC_API_KEY=...` in a `.env` file in the repo root, which is git-ignored and read at server start), and rule-based tips otherwise. `DANCECV_COACH_LLM=0` forces rule-based tips; `DANCECV_COACH_MODEL` picks the model.

Command line, without the UI:

```bash
.venv/bin/python run_pipeline.py ref.mp4 comp.mp4             # align, score, write outputs/runs/... (plus a debug video; --no-debug skips it)
.venv/bin/python run_pipeline.py ref.mp4 comp.mp4 --offset 0  # fixed offset instead of audio matching
.venv/bin/python sanity_checks.py --ref ref.mp4 --comp comp.mp4
.venv/bin/python calibrate.py --add results.json --label similar --annotator you   # rate a scored pair
.venv/bin/python calibrate.py                                 # refit score bands from calibration/labels.json
```

## How it works

1. **Align** (`dancecv/alignment/audio.py`): finds the comparison's music in the reference by exact waveform matching, falling back to noise-robust log-mel matching; confirms the offset across 3 s sections, corrects a constant playback-speed difference, and rejects clips with no reliable shared music. Both videos are cut to the shared part as frame-locked 30 fps clips.
2. **Track** (`dancecv/pose.py`): MediaPipe pose landmarks for every frame, cached per file.
3. **Score** (`dancecv/normalize.py`, `scoring.py`, `segments.py`, `freestyle.py`): limb directions compared with timing tolerance and mirror detection. A constant whole-video time shift is removed before scoring and reported once as a note. Moments are flagged where the whole body drops below the threshold, or where one body part is far off for a sustained stretch; freestyle sections are left out.
   Body shapes that no single limb shows (feet together vs apart, hands together vs apart, facing the camera vs turned; `dancecv/shapes.py`) are scored too, and flag a moment on their own when clearly different.
   Each moment lists every problem found: timing (early/late beyond the tolerance), limb angles measured at the corrected timing, body shapes, arms or legs swapped, a section danced mirrored, and moves missed or held.
4. **Explain and coach** (`dancecv/explain.py`, `facts.py`, `coach.py`): measured reasons for the score, and advice whose every tip cites the facts it is based on.

**Several dancers.** Every job starts with one dancer per video. To compare more people, click **Match up dancers** under the videos and set how many dancers are in each video (up to 4). Each dancer is tracked and numbered, and every pairing is scored separately: one reference dancer is compared with everyone in the comparison video, or with several on both sides they pair up left to right. Pick who matches whom in the Coach tab's pairing buttons, the "Match dancers" menus, or by clicking a numbered dancer in a video; a pairing that isn't scored yet is scored in a few seconds. Each pairing has its own score, moments, freestyle sections and coaching. On the command line: `--ref-dancers 1 --comp-dancers 3 [--pair 1-2]`. Multi-person tracking detects every frame afresh (about 1.7x slower than a solo video).

**Matching up dancers by clicking.** In the same panel, pause on a moment when everyone is in view and click each dancer, in the order you want them numbered (up to the number you set, for the reference and/or comparison video). Tracking restarts from your clicks, follows only the people you clicked and ignores the rest, and every pairing is re-scored. If you change a number and don't click, that video is tracked automatically for that many people, left to right. Everyone MediaPipe detects is cached the first time, so this takes seconds. If nobody is under a click, the earlier results are kept and the app says so. Clicks are saved in `dancers.json` and kept on later re-scores. Tracking follows position only, so dancers who overlap heavily, or whom the detector keeps missing, can still be swapped for stretches. When that happens, move to a later moment and click everyone again in the same order: each stretch of the video is tracked from the nearest clicks, so a drift can't carry on past the next set. Pick moments where the dancers are apart.

Inputs are a video file or a public TikTok link (downloaded with yt-dlp) per side.

## Where things are defined

Each of these has exactly one definition; everything else reads it from there.

| What | Defined in |
| --- | --- |
| Tunable parameters, score thresholds, input limits | `dancecv/config.py` |
| `alignment.json` / `results.json` formats | `dancecv/contract.py` (`frontend/src/types.ts` mirrors it; `tests/test_contract_mirror.py` checks they match) |
| API endpoints | `server/app.py` |
| FFmpeg / FFprobe calls | `dancecv/video_io.py` and the clip export in `dancecv/alignment/audio.py` |
| Score bands (good / similar / different) | `calibration/thresholds.json`, fitted by `calibrate.py` |

The UI reads thresholds from each job's results and limits from `GET /api/limits`, so it has no copies of its own.

## Tests

```bash
.venv/bin/python -m pytest tests
(cd frontend && npx tsc -b && npx oxlint src)
```

## Repository layout

```
dancecv/          pipeline: alignment, pose, scoring, explanations, coaching, calibration
server/app.py     FastAPI server (jobs, media, calibration, freestyle, coaching)
frontend/         React + TypeScript UI
tests/            pytest suite
calibration/      human ratings and fitted score bands
scripts/          model download
ablation_results/ ablation study data used in the report
outputs/          job data and caches (not tracked)
```
