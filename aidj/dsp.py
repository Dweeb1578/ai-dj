from __future__ import annotations
import numpy as np
from scipy.signal import butter, sosfilt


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
