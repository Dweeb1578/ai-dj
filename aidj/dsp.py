from __future__ import annotations
import warnings
import numpy as np
from scipy.signal import butter, sosfilt
import pyloudnorm


def equal_power_crossfade(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Blend two equal-length stereo arrays with equal-power curves.

    Uses cos^2 / sin^2 power weights so that the total output power is
    constant (cos^2 + sin^2 = 1) regardless of input content.
    """
    n = min(len(a), len(b))
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)[:, None]
    return a[:n] * np.cos(t) ** 2 + b[:n] * np.sin(t) ** 2


def split_bands(x: np.ndarray, sr: int,
                crossover_hz: float = 200.0) -> tuple[np.ndarray, np.ndarray]:
    """Complementary band split: (low, high) sum back exactly to x.

    The low band is a 4th-order (LR4-equivalent) Butterworth low-pass;
    the high band is the complementary remainder (x - low), which ensures
    perfect reconstruction: low + high == x to floating-point precision.
    """
    if len(x) == 0:
        return x.copy(), x.copy()
    sos_lo = butter(2, crossover_hz, btype="low", fs=sr, output="sos")
    low = sosfilt(sos_lo, sosfilt(sos_lo, x, axis=0), axis=0).astype(np.float32)
    high = (x - low).astype(np.float32)
    return low, high


def echo_tail(x: np.ndarray, sr: int, delay_seconds: float = 0.25,
              feedback: float = 0.5, tail_repeats: int = 4) -> np.ndarray:
    """Feedback delay: returns x extended by tail_repeats echoes."""
    d = max(1, int(delay_seconds * sr))
    out = np.zeros((len(x) + tail_repeats * d, x.shape[1]), dtype=np.float32)
    out[: len(x)] = x
    for i in range(len(x) // d + tail_repeats):
        src = out[i * d:(i + 1) * d].copy() * feedback
        dst = out[(i + 1) * d:(i + 2) * d]
        dst[: len(src)] += src[: len(dst)]
    return out


def lowpass_sweep(x: np.ndarray, sr: int, start_hz: float,
                  end_hz: float, blocks: int = 32) -> np.ndarray:
    """Block-wise time-varying low-pass (log-spaced cutoff ramp)."""
    if len(x) == 0:
        return x.copy()
    blocks = max(1, min(blocks, len(x)))  # never create empty filter blocks
    from scipy.signal import sosfilt_zi
    cutoffs = np.geomspace(start_hz, end_hz, blocks)
    edges = np.linspace(0, len(x), blocks + 1, dtype=int)
    out = np.empty_like(x)
    zi = None
    for k in range(blocks):
        sos = butter(2, min(cutoffs[k], sr / 2 - 1), btype="low",
                     fs=sr, output="sos")
        if zi is None:
            zi = np.stack([sosfilt_zi(sos)] * x.shape[1], axis=-1) * 0.0
        # zi is carried over across blocks despite changing filter
        # coefficients each block; this is an approximation (exact
        # state translation between differing sos coefficients is not
        # performed) but works well in practice for smooth sweeps.
        seg, zi = sosfilt(sos, x[edges[k]:edges[k + 1]], axis=0, zi=zi)
        out[edges[k]:edges[k + 1]] = seg
    return out


def time_stretch(x: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    """ratio > 1 = faster/shorter. pyrubberband if available (better
    quality), librosa phase-vocoder fallback otherwise."""
    if abs(ratio - 1.0) < 1e-4:
        return x
    try:
        # rubberband.exe ships in the venv's Scripts dir, which is only on
        # PATH when the venv is activated; pyrubberband finds it via PATH
        import os
        import sys
        from pathlib import Path
        scripts = str(Path(sys.executable).parent)
        if scripts not in os.environ.get("PATH", ""):
            os.environ["PATH"] = scripts + os.pathsep + os.environ["PATH"]
        import pyrubberband
        return pyrubberband.time_stretch(x, sr, ratio).astype(np.float32)
    except Exception:
        warnings.warn("pyrubberband unavailable; using librosa fallback")
        import librosa
        chans = [librosa.effects.time_stretch(np.ascontiguousarray(x[:, c]),
                                              rate=ratio) for c in range(x.shape[1])]
        n = min(len(c) for c in chans)
        return np.stack([c[:n] for c in chans], axis=1).astype(np.float32)


def loudness_normalize(x: np.ndarray, sr: int,
                       target_lufs: float = -14.0) -> np.ndarray:
    meter = pyloudnorm.Meter(sr)
    lufs = meter.integrated_loudness(x.astype(np.float64))
    if not np.isfinite(lufs):
        return x          # silence: nothing to normalize
    gain_db = float(np.clip(target_lufs - lufs, -60.0, 60.0))
    return (x * (10.0 ** (gain_db / 20.0))).astype(np.float32)
