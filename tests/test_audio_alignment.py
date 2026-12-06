"""dancecv.alignment.audio: offset/speed estimation, clip export and alignment.json."""
import json
import subprocess

import numpy as np
import pytest
from scipy import signal
from scipy.io.wavfile import write

from dancecv.alignment import audio
from dancecv.contract import Alignment, load_alignment, save_alignment

SR = audio.SR


def noise_track(seconds=16):
    return np.random.default_rng(8).normal(0, .15, seconds * SR)


def music(seed=24, seconds=22):
    """Uneven notes with changing pitch, harmonics and percussion (not periodic noise)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(seconds * SR)
    for onset in np.arange(.15, seconds - 1, .23):
        start = int((onset + rng.uniform(-.05, .05)) * SR)
        n = int(rng.uniform(.18, .65) * SR)
        t = np.arange(n) / SR
        f = rng.choice([164.81, 196, 220, 261.63, 293.66, 329.63, 392, 440, 523.25])
        note = (np.sin(2 * np.pi * f * t) + .4 * np.sin(4 * np.pi * f * t)) * np.exp(-t * 8)
        note += .15 * rng.normal(size=n) * np.exp(-t * 40)
        out[start:start + n] += note * rng.uniform(.2, .7)
    return out / max(np.max(np.abs(out)), 1)


def room(samples):
    """Phone-speaker recording: distortion, band-limiting, reflections, background noise."""
    sos = signal.butter(3, [250, 2400], fs=SR, btype='bandpass', output='sos')
    z = signal.sosfilt(sos, np.tanh(samples * 5))
    z = z + .55 * np.pad(z[:-280], (280, 0)) + .3 * np.pad(z[:-640], (640, 0))
    return z + np.random.default_rng(81).normal(0, np.std(z) * .7, len(z))


def make_video(path, samples, fps=30):
    wav = path.with_suffix('.wav')
    write(wav, SR, samples.astype('float32'))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc2=size=160x240:rate={fps}',
                    '-i', str(wav), '-t', str(len(samples) / SR), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', str(path)], check=True)


def clip_frames(path):
    info = json.loads(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
         'stream=avg_frame_rate,nb_read_frames,start_time', '-of', 'json', str(path)]))['streams'][0]
    assert info['avg_frame_rate'] == '30/1'
    assert float(info['start_time']) == 0
    return int(info['nb_read_frames'])


# ---- estimation ----------------------------------------------------------------------------

@pytest.mark.parametrize('offset', [-2.125, 0, 1.375])
def test_offset_sign_clean(offset):
    song = noise_track()
    a = 24000
    b = a - round(offset * SR)
    comp = song[b:b + 72000] * .6 + np.random.default_rng(2).normal(0, .008, 72000)
    found, confidence = audio.estimate_offset(song[a:a + 64000], comp)
    assert found == pytest.approx(offset, abs=1 / SR)
    assert confidence > .9


@pytest.mark.parametrize('offset', [-2.137, 1.373])
def test_offset_room_recording(offset):
    clean = music()
    a = 32000
    b = a - round(offset * SR)
    found, confidence = audio.estimate_offset(clean[a:a + 96000], room(clean)[b:b + 104000])
    assert abs(found - offset) < .04
    assert 0 < confidence < audio.LOW_CONFIDENCE  # accepted with a warning, not rejected


def test_feature_matching_when_waveform_fails(monkeypatch):
    def rejected(*args, **kwargs):
        raise ValueError('No waveform match')

    monkeypatch.setattr(audio, '_waveform_offset', rejected)
    song = music()
    a, offset = 32000, 1.373
    b = a - round(offset * SR)
    found, _ = audio.estimate_offset(song[a:a + 96000], room(song)[b:b + 104000])
    assert abs(found - offset) < .04


def test_rejects_silence_and_unrelated_music():
    with pytest.raises(ValueError, match='silent'):
        audio.estimate_offset(np.zeros(32000), noise_track(4))
    with pytest.raises(ValueError, match='No reliable'):
        audio.estimate_offset(noise_track(4), np.random.default_rng(77).normal(0, .1, 32000))
    with pytest.raises(ValueError, match='No reliable'):
        audio.estimate_offset(music(1), room(music(90)))


@pytest.mark.parametrize('scale', [.95, 1.05])
def test_speed_correction(scale):
    song = music(seconds=22)
    comparison = signal.resample(room(song), round(len(song) * scale))
    offset, found_scale, confidence = audio.estimate_mapping(song[16000:128000], comparison)
    assert abs(found_scale - scale) < .005
    assert abs(offset - 2 * scale) < .06
    assert 0 < confidence <= 1


# ---- align(): clips + alignment.json ------------------------------------------------------

@pytest.mark.parametrize('offset', [-1.25, 1.375])
def test_align_exports_frame_locked_clips(tmp_path, offset):
    song = noise_track()
    a = 24000
    b = a - round(offset * SR)
    inputs = tmp_path / 'in'
    inputs.mkdir()
    ref, comp = inputs / 'reference.mp4', inputs / 'comparison.mp4'
    make_video(ref, song[a:a + 64000], 24)
    make_video(comp, song[b:b + 72000], 60)
    out = tmp_path / 'job'

    al = audio.align(ref, comp, out)

    assert al.aligner == 'audio' and al.warnings == []
    assert al.offset_seconds == pytest.approx(offset, abs=.003)
    assert al.comparison_time_scale == pytest.approx(1)
    assert al.overlap_start_ref == pytest.approx(max(0, -offset), abs=.003)
    # Paths are relative to the job folder, so the folder can move.
    saved = json.loads((out / 'alignment.json').read_text())
    assert saved['reference_video'] == '../in/reference.mp4'
    assert saved['reference_trimmed'] == audio.REFERENCE_CLIP
    loaded = load_alignment(out / 'alignment.json')
    lengths = [clip_frames(p) for p in (loaded.reference_trimmed, loaded.comparison_trimmed)]
    assert lengths == [round(loaded.overlap_duration * 30)] * 2
    # The exported clips are in sync with each other.
    exported = [audio.audio_samples(p, audio.media_info(p)) for p in (loaded.reference_trimmed, loaded.comparison_trimmed)]
    residual, _ = audio.estimate_offset(*exported)
    assert abs(residual) < .005


def test_align_noisy_recording_warns(tmp_path):
    song = music()
    a, offset = 32000, 1.373
    b = a - round(offset * SR)
    ref, comp = tmp_path / 'reference.mp4', tmp_path / 'comparison.mp4'
    make_video(ref, song[a:a + 96000], 24)
    make_video(comp, room(song)[b:b + 104000], 30)
    al = audio.align(ref, comp, tmp_path / 'job')
    assert abs(al.offset_seconds - offset) < .04
    assert any('limited confidence' in w for w in al.warnings)


def test_align_fixed_offset_skips_matching(tmp_path, monkeypatch):
    monkeypatch.setattr(audio, 'estimate_mapping', lambda *a: pytest.fail('should not match audio'))
    ref = tmp_path / 'reference.mp4'
    make_video(ref, noise_track(8))
    al = audio.align(ref, ref, tmp_path / 'job', offset=0.5)
    assert (al.aligner, al.offset_seconds, al.alignment_confidence) == ('fixed-offset', 0.5, 1.0)
    assert al.overlap_end_ref == pytest.approx(7.5, abs=.04)


def test_align_rejects_unrelated_audio(tmp_path):
    ref, comp = tmp_path / 'r.mp4', tmp_path / 'c.mp4'
    make_video(ref, music(1, seconds=12))
    make_video(comp, room(music(90, seconds=12)))
    with pytest.raises(ValueError):
        audio.align(ref, comp, tmp_path / 'job')
    assert not (tmp_path / 'job' / 'alignment.json').exists()


def test_align_rejects_out_of_range_duration(tmp_path):
    short = tmp_path / 'short.mp4'
    make_video(short, noise_track(2))
    with pytest.raises(ValueError, match='seconds long'):
        audio.align(short, short, tmp_path / 'job')


def test_external_alignment_without_clips_is_exported_the_same_way(tmp_path):
    """The pipeline cuts clips for an alignment.json made elsewhere with export_clips, like align()."""
    from dancecv import pipeline

    ref = tmp_path / 'reference.mp4'
    make_video(ref, noise_track(8))
    save_alignment(Alignment(reference_video=str(ref), comparison_video=str(ref), offset_seconds=0.0,
                             overlap_start_ref=1.0, overlap_end_ref=5.0, reference_fps=30, comparison_fps=30,
                             alignment_confidence=1.0), tmp_path / 'alignment.json')

    class Stop(Exception):
        pass

    def stop(clip, *a, **kw):
        raise Stop(clip)

    original = pipeline.extract_poses
    pipeline.extract_poses = stop
    try:
        with pytest.raises(Stop) as e:
            pipeline.run_from_alignment(tmp_path / 'alignment.json', tmp_path)
    finally:
        pipeline.extract_poses = original
    assert e.value.args[0].endswith(audio.REFERENCE_CLIP)
    assert clip_frames(tmp_path / audio.REFERENCE_CLIP) == clip_frames(tmp_path / audio.COMPARISON_CLIP) == 120
