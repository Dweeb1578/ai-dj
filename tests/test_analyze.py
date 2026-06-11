import numpy as np
import soundfile as sf
from aidj.analyze import analyze_track, detect_key

SR = 44100


def write_click_track(path, bpm=120.0, seconds=20.0):
    n = int(SR * seconds)
    x = np.zeros(n, dtype=np.float32)
    spb = int(SR * 60.0 / bpm)
    for i in range(0, n, spb):
        x[i:i + 200] = 0.9
    sf.write(path, np.stack([x, x], axis=1), SR)


def test_detect_key_c_major_triad():
    t = np.arange(SR * 3) / SR
    chord = sum(np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0))
    key = detect_key(chord.astype(np.float32), SR)
    assert key == "C major"


def test_analyze_click_track_tempo_and_cache(tmp_path):
    wav = tmp_path / "click.wav"
    write_click_track(str(wav), bpm=120.0)
    cache = tmp_path / "cache"
    a = analyze_track(str(wav), cache_dir=str(cache), use_allin1=False)
    assert abs(a.tempo - 120.0) < 5.0 or abs(a.tempo - 60.0) < 3.0
    assert a.downbeats and a.sections and a.duration > 19
    # second call must hit the cache (no recompute): same object content
    a2 = analyze_track(str(wav), cache_dir=str(cache), use_allin1=False)
    assert a2 == a
    assert len(list(cache.glob("*.json"))) == 1
