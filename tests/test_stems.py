from unittest.mock import patch

import numpy as np
import soundfile as sf
import pytest

from aidj.models import MixPlan, Transition
from aidj.render import render_mix

SR = 44100


def write_tone(path, freq, seconds=30.0, amp=0.2):
    t = np.arange(int(SR * seconds)) / SR
    x = (np.sin(2 * np.pi * freq * t) * amp).astype(np.float32)
    sf.write(path, np.stack([x, x], axis=1), SR)


def two_track_plan(a, b, style, overlap=4.0):
    return MixPlan(
        order=[0, 1], tracks=[a, b],
        transitions=[Transition(
            from_idx=0, to_idx=1, style=style,
            exit_time=24.0, entry_time=2.0, length_bars=8,
            overlap_seconds=overlap, stretch_ratio=1.0)],
    )


def _fake_split(x, sr, cache_key=None):
    return x * 0.3, x * 0.7


def test_acapella_in_render_duration_and_cues(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 660.0)
    out = str(tmp_path / "mix.wav")
    with patch("aidj.stems.split_vocals_cached", side_effect=_fake_split):
        cues = render_mix(two_track_plan(a, b, "acapella_in"), out_path=out, preview=False)
    y, _ = sf.read(out, dtype="float32")
    assert np.all(np.isfinite(y))
    # Same geometry as a post-exit blend: A plays 0->24, blends A[24:28]
    # with B[2:6] (4 s), then B continues 6->30. Total = 24 + 4 + 24 = 52 s.
    info = sf.info(out)
    assert abs(info.frames / SR - 52.0) < 1.5
    assert len(cues["tracks"]) == 2
    assert cues["tracks"][1]["mix_start"] < cues["tracks"][0]["mix_end"]


def test_instrumental_in_render_duration_and_cues(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 660.0)
    out = str(tmp_path / "mix.wav")
    with patch("aidj.stems.split_vocals_cached", side_effect=_fake_split):
        cues = render_mix(two_track_plan(a, b, "instrumental_in"), out_path=out, preview=False)
    y, _ = sf.read(out, dtype="float32")
    assert np.all(np.isfinite(y))
    # Pre-exit overlap: A plays 0->(24-4)=20, blends A[20:24] with B[2:6]
    # (4 s), then B continues from 2+4=6 -> 30. Total = 20 + 4 + 24 = 48 s.
    info = sf.info(out)
    assert abs(info.frames / SR - 48.0) < 1.5
    assert len(cues["tracks"]) == 2
    assert cues["tracks"][1]["mix_start"] < cues["tracks"][0]["mix_end"]


@pytest.mark.slow
def test_split_vocals_real_demucs():
    from aidj.stems import split_vocals

    rng = np.random.default_rng(0)
    seconds = 3.0
    n = int(SR * seconds)
    t = np.arange(n) / SR
    tone = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    noise = rng.standard_normal(n).astype(np.float32) * 0.05
    mono = (tone * 0.2 + noise).astype(np.float32)
    x = np.stack([mono, mono], axis=1)

    vocals, instrumental = split_vocals(x, SR)

    assert vocals.shape == x.shape
    assert instrumental.shape == x.shape
    assert np.all(np.isfinite(vocals))
    assert np.all(np.isfinite(instrumental))
    assert np.allclose(vocals + instrumental, x, atol=1e-3)


@pytest.mark.parametrize("style", ["acapella_in", "instrumental_in"])
def test_stem_failure_falls_back_to_crossfade(tmp_path, style):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 660.0)
    out = str(tmp_path / "mix.wav")
    with patch("aidj.stems.split_vocals_cached", side_effect=RuntimeError("boom")):
        with pytest.warns(UserWarning, match="stem separation failed"):
            cues = render_mix(two_track_plan(a, b, style), out_path=out, preview=False)
    y, _ = sf.read(out, dtype="float32")
    assert np.all(np.isfinite(y))
    assert len(cues["transitions"]) == 1
