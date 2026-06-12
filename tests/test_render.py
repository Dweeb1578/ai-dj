import json
import numpy as np
import soundfile as sf
from aidj.models import MixPlan, Transition
from aidj.render import render_mix

SR = 44100


def write_tone(path, freq, seconds=30.0, amp=0.2):
    t = np.arange(int(SR * seconds)) / SR
    x = (np.sin(2 * np.pi * freq * t) * amp).astype(np.float32)
    sf.write(path, np.stack([x, x], axis=1), SR)


def two_track_plan(a, b, style="bass_swap", overlap=4.0):
    return MixPlan(
        order=[0, 1], tracks=[a, b],
        transitions=[Transition(
            from_idx=0, to_idx=1, style=style,
            exit_time=24.0, entry_time=2.0, length_bars=8,
            overlap_seconds=overlap, stretch_ratio=1.0)],
    )


def test_render_duration_and_cues(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 660.0)
    out = str(tmp_path / "mix.wav")
    cues = render_mix(two_track_plan(a, b), out_path=out, preview=False)
    info = sf.info(out)
    # A plays full volume 0->24, then blends its outro A[24:28] with B[2:6]
    # (4 s), then B continues 6->30. Total = 24 + 4 + 24 = 52 s.
    assert abs(info.frames / SR - 52.0) < 1.5
    assert len(cues["tracks"]) == 2
    assert cues["tracks"][1]["mix_start"] < cues["tracks"][0]["mix_end"]


def test_no_loudness_jump_at_seam(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 523.0)
    out = str(tmp_path / "mix.wav")
    cues = render_mix(two_track_plan(a, b), out_path=out, preview=False)
    y, _ = sf.read(out, dtype="float32")
    seam = int(cues["transitions"][0]["mix_time"] * SR)
    w = SR // 4
    rms_pre = np.sqrt(np.mean(y[seam - 2 * w: seam - w] ** 2))
    rms_post = np.sqrt(np.mean(y[seam + w: seam + 2 * w] ** 2))
    db = 20 * np.log10(rms_post / rms_pre)
    assert abs(db) < 1.5    # spec: no >1.5 dB jump at seams


def test_slam_cut_has_zero_overlap(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 660.0)
    out = str(tmp_path / "mix.wav")
    plan = two_track_plan(a, b, style="slam_cut", overlap=0.0)
    cues = render_mix(plan, out_path=out, preview=False)
    assert abs(sf.info(out).frames / SR - 52.0) < 1.5  # 24 + 28, no overlap


def test_preview_is_short(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 660.0)
    out = str(tmp_path / "preview.wav")
    render_mix(two_track_plan(a, b), out_path=out, preview=True)
    assert sf.info(out).frames / SR < 35.0   # ~30 s around 1 seam + gap


def test_three_track_render_no_empty_middle(tmp_path):
    paths = []
    for i, f in enumerate((440.0, 523.0, 660.0)):
        p = str(tmp_path / f"{i}.wav")
        write_tone(p, f, seconds=20.0)
        paths.append(p)
    plan = MixPlan(
        order=[0, 1, 2], tracks=paths,
        transitions=[
            Transition(0, 1, "ambient_fade", exit_time=18.0, entry_time=10.0,
                       length_bars=8, overlap_seconds=8.0, stretch_ratio=1.0),
            # middle track: playback starts at 10+8=18, exit at 19 -> only 1 s left
            Transition(1, 2, "ambient_fade", exit_time=19.0, entry_time=0.0,
                       length_bars=8, overlap_seconds=8.0, stretch_ratio=1.0),
        ],
    )
    out = str(tmp_path / "mix.wav")
    cues = render_mix(plan, out_path=out, preview=False)
    y, _ = sf.read(out, dtype="float32")
    assert np.all(np.isfinite(y))
    # monotonic, sane cues
    assert cues["tracks"][0]["mix_end"] <= cues["tracks"][1]["mix_end"] <= cues["tracks"][2]["mix_end"]
