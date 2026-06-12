from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from aidj.analyze import _file_sha1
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


def _edge_ramp(n: int, up_seconds: float = 0.0,
              down_start_seconds: float = 0.0) -> np.ndarray:
    """A (n, 1) envelope, 1.0 by default.

    - If up_seconds > 0: ramps 0 -> 1 over the first up_seconds.
    - If down_start_seconds > 0: ramps 1 -> 0 over the final
      down_start_seconds.
    Both may be combined; if the ramps would overlap they are clamped so
    they meet in the middle rather than crossing.
    """
    env = np.ones(n, dtype=np.float32)
    up_n = min(n, int(up_seconds * SR))
    down_n = min(n, int(down_start_seconds * SR))
    if up_n + down_n > n:
        # shrink proportionally so the ramps meet but don't overlap
        scale = n / (up_n + down_n) if (up_n + down_n) > 0 else 1.0
        up_n = int(up_n * scale)
        down_n = int(down_n * scale)
    if up_n > 0:
        env[:up_n] *= np.linspace(0.0, 1.0, up_n, dtype=np.float32)
    if down_n > 0:
        env[n - down_n:] *= np.linspace(1.0, 0.0, down_n, dtype=np.float32)
    return env[:, None]


def _edge_pulse(n: int, fade_out_seconds: float = 0.0,
               fade_in_seconds: float = 0.0) -> np.ndarray:
    """A (n, 1) envelope, 0.0 by default -- the inverse shape of
    _edge_ramp. Used for material that should briefly poke in/out at the
    edges of a blend region instead of being silent or full-volume
    throughout.

    - If fade_out_seconds > 0: ramps 1 -> 0 over the first fade_out_seconds,
      then stays at 0.
    - If fade_in_seconds > 0: stays at 0, then ramps 0 -> 1 over the final
      fade_in_seconds.
    Both may be combined; if the ramps would overlap they are clamped so
    they meet in the middle rather than crossing.
    """
    env = np.zeros(n, dtype=np.float32)
    out_n = min(n, int(fade_out_seconds * SR))
    in_n = min(n, int(fade_in_seconds * SR))
    if out_n + in_n > n:
        scale = n / (out_n + in_n) if (out_n + in_n) > 0 else 1.0
        out_n = int(out_n * scale)
        in_n = int(in_n * scale)
    if out_n > 0:
        env[:out_n] = np.linspace(1.0, 0.0, out_n, dtype=np.float32)
    if in_n > 0:
        env[n - in_n:] = np.linspace(0.0, 1.0, in_n, dtype=np.float32)
    return env[:, None]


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


CONTEXT_SECONDS = 2.0  # ±context added around the overlap region for scoring


def render_transition_region(audio_a: np.ndarray, audio_b: np.ndarray,
                              t: Transition, sr: int = SR) -> np.ndarray:
    """Render ~the overlap region for transition `t` plus up to
    CONTEXT_SECONDS of A-only audio before it and B-only audio after it, for
    scoring purposes. Does NOT touch disk and does NOT use stem separation:
    stem styles (acapella_in/instrumental_in) fall back to the equal-power
    crossfade path here, so their score reflects only blend geometry/loudness,
    not the vocal/instrumental split.
    """
    ctx = int(CONTEXT_SECONDS * sr)
    e = int(t.exit_time * sr)
    ov = int(t.overlap_seconds * sr)
    b0 = int(t.entry_time * sr)

    if t.style == "slam_cut":
        # butt-joint: last 2 s of A's pre-exit material + first 2 s of B
        # from entry
        a_pre = audio_a[max(0, e - ctx):e]
        b_post = audio_b[b0:b0 + ctx]
        return np.concatenate([a_pre, b_post], axis=0)

    if t.style == "echo_out":
        a_pre = audio_a[max(0, e - ov - ctx):max(0, e - ov)]
        tail = echo_tail(audio_a[max(0, e - ov):e], sr,
                         delay_seconds=0.25, feedback=0.5)
        head = audio_b[b0:b0 + len(tail)]
        n = min(len(tail), len(head))
        echo_region = tail[:n] * 0.7 + head[:n]
        b_post = audio_b[b0 + n:b0 + n + ctx]
        return np.concatenate([a_pre, echo_region, b_post], axis=0)

    # blend styles (incl. stem styles, via crossfade fallback)
    a_pre = audio_a[max(0, e - ctx):e]
    head = audio_b[b0:b0 + int(ov * t.stretch_ratio) + sr]
    head = time_stretch(head, sr, t.stretch_ratio)[:ov]
    tail = audio_a[e:min(len(audio_a), e + ov)]
    if t.style in ("acapella_in", "instrumental_in"):
        # stem styles: crossfade fallback for scoring (no demucs here)
        n = min(len(tail), len(head))
        blended = equal_power_crossfade(tail[:n], head[:n])
    else:
        blended = _blend(tail, head, t.style)
    b_post = audio_b[b0 + len(blended):b0 + len(blended) + ctx]
    return np.concatenate([a_pre, blended, b_post], axis=0)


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

    sha_cache: dict[str, str] = {}

    def _sha(path: str) -> str:
        if path not in sha_cache:
            sha_cache[path] = _file_sha1(path)
        return sha_cache[path]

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
            elif t.style == "acapella_in":
                emit(audio[pos:max(pos, e)])          # A full volume through exit
                seam = written
                head = nxt[b0:b0 + int(ov * t.stretch_ratio) + SR]
                head = time_stretch(head, SR, t.stretch_ratio)[:ov]
                tail = audio[e:min(len(audio), e + ov)]   # A's outro
                n = min(len(tail), len(head))
                tail, head = tail[:n], head[:n]
                try:
                    from aidj.stems import split_vocals_cached
                    a_start = max(pos, e)
                    a_key = f"{_sha(plan.tracks[t.from_idx])}_{a_start}_{a_start + n}"
                    b_key = f"{_sha(plan.tracks[t.to_idx])}_{b0}_{b0 + n}_r{t.stretch_ratio:.4f}"
                    a_voc, a_instr = split_vocals_cached(tail, SR, cache_key=a_key)
                    b_voc, b_instr = split_vocals_cached(head, SR, cache_key=b_key)
                    m = min(len(a_voc), len(a_instr), len(b_voc), len(b_instr))
                    a_voc, a_instr = a_voc[:m], a_instr[:m]
                    b_voc, b_instr = b_voc[:m], b_instr[:m]
                    env_a = _edge_ramp(m, down_start_seconds=1.0)   # A's instrumental fades out
                    env_b = _edge_ramp(m, up_seconds=1.0)           # B's vocals ramp in
                    edge = min(0.5, m / SR / 4)
                    a_voc_env = _edge_pulse(m, fade_out_seconds=edge)    # A's vocals exit quickly
                    b_instr_env = _edge_pulse(m, fade_in_seconds=edge)   # B's instrumental arrives quickly
                    blended = (a_instr * env_a + b_voc * env_b
                               + a_voc * a_voc_env + b_instr * b_instr_env)
                except Exception:
                    warnings.warn("stem separation failed; falling back to crossfade")
                    blended = equal_power_crossfade(tail, head)
                emit(blended)
                consumed = b0 + len(blended)
            elif t.style == "instrumental_in":
                a_start = max(pos, e - ov)
                emit(audio[pos:a_start])
                seam = written
                tail = audio[a_start:e]   # A's last bars before exit
                head = nxt[b0:b0 + int(ov * t.stretch_ratio) + SR]
                head = time_stretch(head, SR, t.stretch_ratio)[:ov]
                n = min(len(tail), len(head))
                tail, head = tail[:n], head[:n]
                try:
                    from aidj.stems import split_vocals_cached
                    a_key = f"{_sha(plan.tracks[t.from_idx])}_{a_start}_{a_start + n}"
                    b_key = f"{_sha(plan.tracks[t.to_idx])}_{b0}_{b0 + n}_r{t.stretch_ratio:.4f}"
                    a_voc, a_instr = split_vocals_cached(tail, SR, cache_key=a_key)
                    b_voc, b_instr = split_vocals_cached(head, SR, cache_key=b_key)
                    m = min(len(a_voc), len(a_instr), len(b_voc), len(b_instr))
                    a_voc, a_instr = a_voc[:m], a_instr[:m]
                    b_voc, b_instr = b_voc[:m], b_instr[:m]
                    env_a = _edge_ramp(m, down_start_seconds=1.0)   # A's vocals fade out
                    env_b = _edge_ramp(m, up_seconds=1.0)           # B's instrumental ramps in
                    edge = min(0.5, m / SR / 4)
                    a_instr_env = _edge_pulse(m, fade_out_seconds=edge)  # A's instrumental exits quickly
                    b_voc_env = _edge_pulse(m, fade_in_seconds=edge)     # B's vocals arrive quickly
                    blended = (a_voc * env_a + b_instr * env_b
                               + a_instr * a_instr_env + b_voc * b_voc_env)
                except Exception:
                    warnings.warn("stem separation failed; falling back to crossfade")
                    blended = equal_power_crossfade(tail, head)
                emit(blended)
                consumed = b0 + len(blended)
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
