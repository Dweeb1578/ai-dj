import numpy as np
from aidj.models import Section, TrackAnalysis
from aidj.plan import build_mix_plan, build_mix_plan_scored, CUT_STYLES

SR = 44100


def analysis(path, tempo, camelot, energy=0.6, n_beats=256):
    spb = 60.0 / tempo
    beats = [i * spb for i in range(n_beats)]
    return TrackAnalysis(
        path=path, tempo=tempo, beats=beats, downbeats=beats[::4],
        sections=[Section("intro", 0, 8 * spb),
                  Section("chorus", 8 * spb, (n_beats - 32) * spb)],
        key="C major", camelot=camelot,
        energy=[energy] * n_beats, duration=n_beats * spb,
    )


_FREQS = {"a": 440.0, "b": 660.0, "c": 523.0}


def _synthetic_track(path: str, duration: float, bpm: float) -> np.ndarray:
    """A tone with a click train on the beat grid -- gives beat_alignment
    and spectral_continuity something non-trivial to measure."""
    freq = _FREQS.get(path, 440.0)
    n = int(SR * duration)
    t = np.arange(n) / SR
    x = (np.sin(2 * np.pi * freq * t) * 0.2).astype(np.float32)
    beat_period = 60.0 / bpm if bpm > 0 else 0.5
    click_len = int(0.01 * SR)
    click_env = np.exp(-np.arange(click_len) / (0.002 * SR)).astype(np.float32)
    n_beats = int(duration / beat_period)
    for k in range(n_beats):
        start = int(k * beat_period * SR)
        end = min(n, start + click_len)
        m = end - start
        x[start:end] += 0.5 * click_env[:m]
    return np.stack([x, x], axis=1)


def _fake_load_for(tracks: dict):
    """Returns a `load` callable for build_mix_plan_scored: path -> audio,
    sized/tempo'd to match the given TrackAnalysis objects."""
    cache: dict[str, np.ndarray] = {}

    def load(path: str) -> np.ndarray:
        if path not in cache:
            a = tracks[path]
            cache[path] = _synthetic_track(path, a.duration + 5.0, a.tempo)
        return cache[path]

    return load


def test_candidates_1_matches_build_mix_plan():
    tracks = [analysis("a", 128, "8B"), analysis("b", 126, "8A")]
    load = _fake_load_for({t.path: t for t in tracks})
    p1 = build_mix_plan(tracks, keep_order=True, vibe=None, seed=3)
    p2 = build_mix_plan_scored(tracks, keep_order=True, vibe=None, seed=3,
                               candidates=1, load=load)
    assert p1 == p2


def test_scored_plan_is_valid_and_deterministic():
    tracks = [analysis("a", 128, "8B"), analysis("b", 126, "8A"),
              analysis("c", 100, "5A")]
    by_path = {t.path: t for t in tracks}
    load = _fake_load_for(by_path)

    p1 = build_mix_plan_scored(tracks, keep_order=False, vibe=None, seed=7,
                               candidates=3, load=load)
    p2 = build_mix_plan_scored(tracks, keep_order=False, vibe=None, seed=7,
                               candidates=3, load=load)
    assert p1 == p2

    assert len(p1.transitions) == 2
    for t in p1.transitions:
        assert 1.0 / 1.08 <= t.stretch_ratio <= 1.08
        assert t.overlap_seconds >= 0
        assert t.entry_time >= 0
        if t.style not in CUT_STYLES:
            a = by_path[p1.tracks[t.from_idx]]
            assert t.exit_time + t.overlap_seconds <= a.duration + 1e-6
