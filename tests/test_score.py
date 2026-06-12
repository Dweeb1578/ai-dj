import numpy as np
from aidj.score import (loudness_smoothness, spectral_continuity,
                        beat_alignment, rank_average)

SR = 44100


def _tone(freq, seconds, amp=0.2, sr=SR):
    t = np.arange(int(sr * seconds)) / sr
    x = (np.sin(2 * np.pi * freq * t) * amp).astype(np.float32)
    return np.stack([x, x], axis=1)


def test_loudness_smoothness_penalizes_step():
    steady = _tone(440.0, 4.0, amp=0.2)
    stepped = _tone(440.0, 4.0, amp=0.2)
    mid = len(stepped) // 2
    # +12 dB step in the second half (amp x4)
    stepped = stepped.copy()
    stepped[mid:] *= 4.0
    assert loudness_smoothness(steady) > loudness_smoothness(stepped)


def test_spectral_continuity_penalizes_frequency_switch():
    steady = _tone(440.0, 4.0, amp=0.2)
    switched = np.concatenate([_tone(440.0, 2.0, amp=0.2),
                               _tone(3000.0, 2.0, amp=0.2)], axis=0)
    assert spectral_continuity(steady) > spectral_continuity(switched)


def _click_train(bpm, seconds, sr=SR):
    x = np.zeros((int(sr * seconds), 2), dtype=np.float32)
    beat_period = 60.0 / bpm
    click_len = int(0.01 * sr)
    click_env = np.exp(-np.arange(click_len) / (0.002 * sr)).astype(np.float32)
    n_beats = int(seconds / beat_period)
    for k in range(n_beats):
        start = int(k * beat_period * sr)
        end = min(len(x), start + click_len)
        n = end - start
        x[start:end, 0] += click_env[:n]
        x[start:end, 1] += click_env[:n]
    return x


def test_beat_alignment_clicks_beat_noise():
    clicks = _click_train(120.0, 8.0)
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal((int(SR * 8.0), 2)) * 0.1).astype(np.float32)
    assert beat_alignment(clicks) > beat_alignment(noise)


def test_rank_average_picks_majority_winner():
    # candidate 1 wins raters 0 and 1, candidate 0 wins rater 2
    scores = [
        [1.0, 1.0, 5.0],   # candidate 0
        [2.0, 2.0, 1.0],   # candidate 1
    ]
    assert rank_average(scores) == 1


def test_rank_average_tie_is_deterministic():
    scores = [
        [1.0, 2.0],
        [1.0, 2.0],
    ]
    a = rank_average(scores)
    b = rank_average(scores)
    assert a == b
    # tie broken by first rater (equal here) -> lexsort picks the last index
    assert a == 1
