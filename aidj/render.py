from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from aidj.dsp import (echo_tail, equal_power_crossfade, loudness_normalize,
                      lowpass_sweep, split_bands, time_stretch)
from aidj.models import MixPlan, Transition

SR = 44100
PREVIEW_PAD = 15.0   # seconds either side of a seam
PREVIEW_GAP = 1.0


def _load(path: str) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    if sr != SR:
        y = soxr.resample(y, sr, SR).astype(np.float32)
    return loudness_normalize(y, SR)


def _blend(tail: np.ndarray, head: np.ndarray, style: str) -> np.ndarray:
    """Render the overlap region for one transition style."""
    n = min(len(tail), len(head))
    tail, head = tail[:n], head[:n]
    if style == "bass_swap":
        lo_a, hi_a = split_bands(tail, SR)
        lo_b, hi_b = split_bands(head, SR)
        # bass hard-swaps at the midpoint; tops crossfade smoothly
        mid = n // 2
        lo = np.concatenate([lo_a[:mid], lo_b[mid:]])
        return lo + equal_power_crossfade(hi_a, hi_b)
    if style == "filter_sweep":
        swept = lowpass_sweep(tail, SR, start_hz=18000.0, end_hz=180.0)
        return equal_power_crossfade(swept, head)
    if style == "ambient_fade":
        return equal_power_crossfade(tail, head)
    raise ValueError(f"style {style} does not use an overlap blend")


def render_mix(plan: MixPlan, out_path: str, preview: bool = False) -> dict:
    """Execute a MixPlan. Returns the cue dict (also written next to
    out_path as <name>.cues.json). Streams to disk chunk by chunk."""
    cues: dict = {"tracks": [], "transitions": []}
    seam_times: list[float] = []
    written = 0.0

    out = sf.SoundFile(out_path, "w", samplerate=SR, channels=2)

    def emit(chunk: np.ndarray) -> None:
        nonlocal written
        out.write(np.clip(chunk, -1.0, 1.0))
        written += len(chunk) / SR

    try:
        idx0 = plan.order[0]
        audio = _load(plan.tracks[idx0])
        pos = 0  # samples already consumed from current track
        cues["tracks"].append({"index": idx0, "path": plan.tracks[idx0],
                               "mix_start": 0.0})

        for t in plan.transitions:
            e = int(t.exit_time * SR)
            ov = int(t.overlap_seconds * SR)
            nxt = _load(plan.tracks[t.to_idx])
            b0 = int(t.entry_time * SR)

            if t.style == "slam_cut":
                emit(audio[pos:max(pos, e)])
                seam = written
                consumed = b0
            elif t.style == "echo_out":
                emit(audio[pos:max(pos, e - ov)])
                seam = written
                tail = echo_tail(audio[max(pos, e - ov):e], SR,
                                 delay_seconds=0.25, feedback=0.5)
                head = nxt[b0:b0 + len(tail)]
                n = min(len(tail), len(head))
                emit(tail[:n] * 0.7 + head[:n])
                consumed = b0 + n
            else:
                emit(audio[pos:max(pos, e)])          # A full volume through exit
                seam = written
                head = nxt[b0:b0 + int(ov * t.stretch_ratio) + SR]
                head = time_stretch(head, SR, t.stretch_ratio)[:ov]
                tail = audio[e:min(len(audio), e + ov)]   # A's outro
                blended = _blend(tail, head, t.style)
                emit(blended)
                consumed = b0 + len(blended)

            cues["tracks"][-1]["mix_end"] = written
            cues["transitions"].append({"from": t.from_idx, "to": t.to_idx,
                                        "style": t.style, "mix_time": seam})
            cues["tracks"].append({"index": t.to_idx,
                                   "path": plan.tracks[t.to_idx],
                                   "mix_start": seam})
            seam_times.append(seam)
            audio, pos = nxt, consumed

        emit(audio[pos:])
        cues["tracks"][-1]["mix_end"] = written
    finally:
        out.close()

    if preview:
        _cut_preview(out_path, seam_times)

    Path(out_path).with_suffix(".cues.json").write_text(json.dumps(cues, indent=2))
    return cues


def _cut_preview(mix_path: str, seam_times: list[float]) -> None:
    """Rewrite mix file as +-15 s windows around each seam, 1 s gaps."""
    info = sf.info(mix_path)
    gap = np.zeros((int(PREVIEW_GAP * SR), 2), dtype=np.float32)
    parts = []
    for s in seam_times:
        a = max(0, int((s - PREVIEW_PAD) * SR))
        b = min(info.frames, int((s + PREVIEW_PAD) * SR))
        win, _ = sf.read(mix_path, start=a, frames=b - a,
                         dtype="float32", always_2d=True)
        parts += [win, gap]
    if parts:
        sf.write(mix_path, np.concatenate(parts[:-1]), SR)


def export_mp3(wav_path: str, mp3_path: str) -> None:
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-i", wav_path,
                    "-codec:a", "libmp3lame", "-q:a", "2", mp3_path],
                   check=True, capture_output=True)
