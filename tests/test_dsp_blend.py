import numpy as np
from aidj.dsp import equal_power_crossfade, split_bands

SR = 44100


def stereo(mono):
    return np.stack([mono, mono], axis=1).astype(np.float32)


def test_equal_power_crossfade_constant_energy():
    n = SR  # 1 s
    a = stereo(np.ones(n))
    b = stereo(np.ones(n))
    out = equal_power_crossfade(a, b)
    # crossfading identical unit signals keeps amplitude within ~1.5 dB of 1.0
    rms = np.sqrt(np.mean(out ** 2))
    assert 0.84 < rms < 1.19


def test_crossfade_endpoints():
    n = SR
    a = stereo(np.ones(n))
    b = stereo(np.zeros(n))
    out = equal_power_crossfade(a, b)
    assert out[0, 0] > 0.99      # starts as A
    assert abs(out[-1, 0]) < 0.01  # ends as B


def test_split_bands_reconstructs():
    rng = np.random.default_rng(0)
    x = stereo(rng.standard_normal(SR).astype(np.float32) * 0.1)
    low, high = split_bands(x, SR, crossover_hz=200.0)
    err = np.max(np.abs((low + high) - x))
    assert err < 1e-5            # complementary split: reconstruction is exact by construction


def test_split_bands_zero_length():
    x = np.zeros((0, 2), dtype=np.float32)
    low, high = split_bands(x, SR)
    assert low.shape == (0, 2) and high.shape == (0, 2)
