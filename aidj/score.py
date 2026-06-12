from __future__ import annotations
import numpy as np

SR = 44100


def loudness_smoothness(x: np.ndarray, sr: int = SR) -> float:
    """Negated max RMS jump (dB) between adjacent 250 ms windows.
    Higher = smoother."""
    w = int(0.25 * sr)
    if len(x) < 2 * w:
        return 0.0
    rms = [np.sqrt(np.mean(x[i:i + w] ** 2)) + 1e-9
           for i in range(0, len(x) - w, w)]
    jumps = np.abs(20 * np.log10(np.array(rms[1:]) / np.array(rms[:-1])))
    return -float(np.max(jumps))


def spectral_continuity(x: np.ndarray, sr: int = SR) -> float:
    """Negated max spectral-flux spike across the region (mel-band L1 flux,
    normalized by median flux). Higher = no jarring timbre jump."""
    import librosa
    mono = x.mean(axis=1)
    S = librosa.feature.melspectrogram(y=mono, sr=sr, n_mels=64, hop_length=1024)
    S = np.log1p(S)
    flux = np.abs(np.diff(S, axis=1)).sum(axis=0)
    med = np.median(flux) + 1e-9
    return -float(np.max(flux) / med)


def beat_alignment(x: np.ndarray, sr: int = SR) -> float:
    """Autocorrelation peak sharpness of the onset envelope -- a blend whose
    two layers share a grid has a cleaner periodic onset pattern.
    Higher = tighter."""
    import librosa
    mono = x.mean(axis=1)
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=512)
    if len(env) < 8 or float(env.std()) < 1e-6:
        return 0.0
    env = (env - env.mean()) / env.std()
    ac = librosa.autocorrelate(env)
    ac = ac / (ac[0] + 1e-9)
    # strongest peak between ~0.25 s and ~2 s lag (typical beat periods)
    lo, hi = int(0.25 * sr / 512), int(2.0 * sr / 512)
    return float(ac[lo:hi].max()) if hi > lo else 0.0


RATERS = (loudness_smoothness, spectral_continuity, beat_alignment)


def rank_average(scores_per_candidate: list[list[float]]) -> int:
    """scores_per_candidate[i][j] = rater j's score for candidate i.
    Returns index of the best candidate by mean rank (higher score = better
    rank). Ties broken by first rater."""
    m = np.array(scores_per_candidate, dtype=float)   # (n_cand, n_raters)
    ranks = m.argsort(axis=0).argsort(axis=0).astype(float)  # 0 = worst
    mean_rank = ranks.mean(axis=1)
    best = int(np.lexsort((m[:, 0], mean_rank))[-1])
    return best
