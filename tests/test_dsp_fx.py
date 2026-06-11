import numpy as np
from aidj.dsp import echo_tail, lowpass_sweep, time_stretch, loudness_normalize

SR = 44100


def stereo(mono):
    return np.stack([mono, mono], axis=1).astype(np.float32)


def test_echo_tail_extends_and_decays():
    x = stereo(np.ones(SR // 2) * 0.5)         # 0.5 s burst
    out = echo_tail(x, SR, delay_seconds=0.25, feedback=0.5, tail_repeats=4)
    assert len(out) == len(x) + 4 * int(0.25 * SR)
    tail = out[len(x):]
    assert np.max(np.abs(tail)) > 0.01          # echoes exist
    assert np.max(np.abs(tail[-int(0.25*SR):])) < np.max(np.abs(tail[:int(0.25*SR)]))


def test_lowpass_sweep_kills_highs_at_closed_end():
    t = np.arange(SR) / SR
    hi = stereo(np.sin(2 * np.pi * 8000 * t) * 0.5)
    out = lowpass_sweep(hi, SR, start_hz=18000.0, end_hz=200.0)
    head_rms = np.sqrt(np.mean(out[: SR // 10] ** 2))
    tail_rms = np.sqrt(np.mean(out[-SR // 10:] ** 2))
    assert tail_rms < head_rms * 0.2


def test_time_stretch_changes_length():
    x = stereo(np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1)
    out = time_stretch(x, SR, ratio=1.05)       # 5 % faster -> shorter
    assert abs(len(out) - SR / 1.05) < SR * 0.02


def test_loudness_normalize_hits_target():
    import pyloudnorm
    x = stereo(np.sin(2 * np.pi * 440 * np.arange(SR * 5) / SR) * 0.05)
    out = loudness_normalize(x, SR, target_lufs=-14.0)
    meter = pyloudnorm.Meter(SR)
    assert abs(meter.integrated_loudness(out.astype(np.float64)) - (-14.0)) < 1.0


def test_loudness_normalize_silence_passthrough():
    x = np.zeros((SR, 2), dtype=np.float32)
    out = loudness_normalize(x, SR)
    assert np.all(np.isfinite(out)) and np.allclose(out, 0.0)


def test_echo_tail_zero_delay_does_not_crash():
    x = stereo(np.ones(1000) * 0.5)
    out = echo_tail(x, SR, delay_seconds=0.0)
    assert np.all(np.isfinite(out)) and len(out) >= len(x)
