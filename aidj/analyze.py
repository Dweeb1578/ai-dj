from __future__ import annotations
import hashlib
import json
import warnings
from pathlib import Path

import librosa
import numpy as np

from aidj.compat import key_to_camelot
from aidj.models import Section, TrackAnalysis

# Krumhansl-Schmuckler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                   2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                   2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_PITCHES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def detect_key(y: np.ndarray, sr: int) -> str:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best, best_key = -2.0, "C major"
    for shift in range(12):
        rolled = np.roll(chroma, -shift)
        for prof, mode in ((_MAJOR, "major"), (_MINOR, "minor")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                c = float(np.corrcoef(rolled, prof)[0, 1])
            if np.isnan(c):
                continue
            if c > best:
                best, best_key = c, f"{_PITCHES[shift]} {mode}"
    return best_key


def _file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _energy_curve(y: np.ndarray, sr: int) -> list[float]:
    hop = int(0.5 * sr)
    energy = [float(np.sqrt(np.mean(y[i:i + hop] ** 2)))
              for i in range(0, len(y), hop)]
    p95 = np.percentile(energy, 95) or 1.0
    return [min(1.0, e / p95) for e in energy]


def _classical_analysis(path: str) -> TrackAnalysis:
    y, sr = librosa.load(path, sr=22050, mono=True)
    duration = len(y) / sr
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    downbeats = beats[::4]  # 4/4 assumption, anchored at first detected beat

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    k = max(2, min(8, int(duration // 30)))
    bounds = librosa.segment.agglomerative(chroma, k)
    times = librosa.frames_to_time(bounds, sr=sr).tolist() + [duration]

    rms = librosa.feature.rms(y=y)[0]
    rms_t = librosa.frames_to_time(np.arange(len(rms)), sr=sr)
    seg_energy = []
    for s, e in zip(times, times[1:]):
        m = rms[(rms_t >= s) & (rms_t < e)]
        seg_energy.append(float(m.mean()) if len(m) else 0.0)
    thresh = np.quantile(seg_energy, 0.65) if seg_energy else 0.0
    sections = []
    for idx, (s, e) in enumerate(zip(times, times[1:])):
        if idx == 0:
            label = "intro"
        elif idx == len(times) - 2:
            label = "outro"
        elif seg_energy[idx] >= thresh:
            label = "chorus"
        else:
            label = "verse"
        sections.append(Section(label, float(s), float(e)))

    key = detect_key(y, sr)
    return TrackAnalysis(
        path=path, tempo=tempo, beats=beats, downbeats=downbeats,
        sections=sections, key=key, camelot=key_to_camelot(key),
        energy=_energy_curve(y, sr), duration=duration,
    )


def _allin1_analysis(path: str) -> TrackAnalysis:
    import allin1
    r = allin1.analyze(path)
    y, sr = librosa.load(path, sr=22050, mono=True)
    duration = len(y) / sr
    key = detect_key(y, sr)
    return TrackAnalysis(
        path=path, tempo=float(r.bpm),
        beats=[float(b) for b in r.beats],
        downbeats=[float(d) for d in r.downbeats],
        sections=[Section(s.label, float(s.start), float(s.end))
                  for s in r.segments],
        key=key, camelot=key_to_camelot(key),
        energy=_energy_curve(y, sr), duration=duration,
    )


def analyze_track(path: str, cache_dir: str = "cache/analysis",
                  use_allin1: bool = True) -> TrackAnalysis:
    """Analyze one track; hash-keyed cache means each file is analyzed once.
    Resumable across crashes because the cache is written per track."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache / f"{_file_sha1(path)}.json"
    if not entry.exists():
        if use_allin1:
            try:
                a = _allin1_analysis(path)
            except Exception as e:  # noqa: BLE001 - any allin1 failure -> fallback
                warnings.warn(f"allin1 failed ({e!r}); classical fallback")
                a = _classical_analysis(path)
        else:
            a = _classical_analysis(path)
        entry.write_text(json.dumps(a.to_json()))
    d = json.loads(entry.read_text())
    d["path"] = path  # file may have moved; hash identity holds
    return TrackAnalysis.from_json(d)
