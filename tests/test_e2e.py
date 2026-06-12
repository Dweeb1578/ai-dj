import numpy as np
import soundfile as sf
from aidj.cli import run_mix

SR = 44100


def tone(path, freq, seconds=30.0, bpm=120.0):
    t = np.arange(int(SR * seconds)) / SR
    x = (np.sin(2 * np.pi * freq * t) * 0.2).astype(np.float32)
    # overlay short percussive clicks on a steady beat grid: a pure
    # sustained sine has a flat onset envelope, so librosa's classical
    # beat tracker returns tempo=0 without some rhythmic content.
    beat_period = 60.0 / bpm
    click_len = int(0.01 * SR)
    click_env = np.exp(-np.arange(click_len) / (0.002 * SR)).astype(np.float32)
    n_beats = int(seconds / beat_period)
    for k in range(n_beats):
        start = int(k * beat_period * SR)
        end = min(len(x), start + click_len)
        x[start:end] += 0.5 * click_env[:end - start]
    sf.write(path, np.stack([x, x], axis=1), SR)


def test_local_dir_end_to_end(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    for i, f in enumerate((440.0, 523.0, 660.0)):
        tone(str(lib / f"{i}.wav"), f)
    out = run_mix(source=str(lib), out_dir=str(tmp_path / "out"),
                  vibe=None, keep_order=True, preview=False,
                  publish=False, seed=1, use_allin1=False, mp3=False,
                  cache_dir=str(tmp_path / "cache"), candidates=1)
    info = sf.info(out)
    assert info.frames > 30 * SR          # mixed something substantial
    assert (tmp_path / "out" / "mix.cues.json").exists()


def test_local_dir_end_to_end_scored(tmp_path):
    # 2-track scored run (candidates=2): exercises build_mix_plan_scored's
    # full path (audio loading + render_transition_region + RATERS) inside
    # run_mix. Kept to 2 tracks / candidates=2 to bound runtime.
    lib = tmp_path / "lib"
    lib.mkdir()
    for i, f in enumerate((440.0, 660.0)):
        tone(str(lib / f"{i}.wav"), f, seconds=30.0)
    out = run_mix(source=str(lib), out_dir=str(tmp_path / "out"),
                  vibe=None, keep_order=True, preview=False,
                  publish=False, seed=1, use_allin1=False, mp3=False,
                  cache_dir=str(tmp_path / "cache"), candidates=2)
    info = sf.info(out)
    assert info.frames > 20 * SR
    assert (tmp_path / "out" / "mix.cues.json").exists()
