import numpy as np
import soundfile as sf

from aidj.models import Section, TrackAnalysis
from aidj.report import build_report, format_report, grade_pair
from aidj.cli import run_report

SR = 44100


def analysis(path, tempo, camelot, energy=0.6, n_beats=256, key="C major"):
    spb = 60.0 / tempo
    beats = [i * spb for i in range(n_beats)]
    return TrackAnalysis(
        path=path, tempo=tempo, beats=beats, downbeats=beats[::4],
        sections=[Section("intro", 0, 8 * spb),
                  Section("chorus", 8 * spb, (n_beats - 32) * spb)],
        key=key, camelot=camelot,
        energy=[energy] * n_beats, duration=n_beats * spb,
    )


def test_grade_a_pair():
    a = analysis("a", 128, "8B")
    b = analysis("b", 126, "8A")
    g = grade_pair(a, b)
    assert g.grade == "A"


def test_grade_b_pair():
    # ratio ~1.16 (within stem-stretch cap, outside beatmatch cap),
    # camelot distance 3
    a = analysis("a", 128, "8B")
    b = analysis("b", 110, "5B")
    g = grade_pair(a, b)
    assert g.grade == "B"


def test_grade_c_pair():
    # ratio 1.33 (hostile, > 1.25), camelot distance 0 (fine), no energy cliff
    a = analysis("a", 128, "8B")
    b = analysis("b", 96, "8B")
    g = grade_pair(a, b)
    assert g.grade == "C"


def test_grade_d_pair():
    # ratio 1.37 (hostile), camelot distance 6 (hostile) -> both axes hostile
    a = analysis("a", 100, "8B", energy=0.9)
    b = analysis("b", 137, "3A", energy=0.2)
    g = grade_pair(a, b)
    assert g.grade == "D"


def test_build_report_flags_misfit_middle_track():
    # a and c are tightly compatible with each other; b is hostile to both
    # on tempo and key, and (with very different energy) produces D seams
    # on both sides when placed in the middle.
    a = analysis("a", 128, "8B", energy=0.9)
    b = analysis("b", 90, "2A", energy=0.1)
    c = analysis("c", 126, "8A", energy=0.9)
    tracks = [a, b, c]
    report = build_report(tracks, keep_order=True)
    assert report.order == [0, 1, 2]
    assert len(report.seams) == 2
    flagged = {idx for idx, _ in report.problem_tracks}
    assert 1 in flagged


def test_format_report_smoke():
    a = analysis("track_one", 128, "8B")
    b = analysis("track_two", 126, "8A")
    tracks = [a, b]
    report = build_report(tracks, keep_order=True)
    text = format_report(report, tracks)
    assert "track_one" in text
    assert "track_two" in text
    assert "Mix order & seam quality" in text
    assert "A" in text
    assert "Legend" in text


def tone(path, freq, seconds=30.0, bpm=120.0):
    t = np.arange(int(SR * seconds)) / SR
    x = (np.sin(2 * np.pi * freq * t) * 0.2).astype(np.float32)
    beat_period = 60.0 / bpm
    click_len = int(0.01 * SR)
    click_env = np.exp(-np.arange(click_len) / (0.002 * SR)).astype(np.float32)
    n_beats = int(seconds / beat_period)
    for k in range(n_beats):
        start = int(k * beat_period * SR)
        end = min(len(x), start + click_len)
        x[start:end] += 0.5 * click_env[:end - start]
    sf.write(path, np.stack([x, x], axis=1), SR)


def test_run_report_cli_smoke(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    for i, f in enumerate((440.0, 523.0, 660.0)):
        tone(str(lib / f"{i}.wav"), f)
    text = run_report(source=str(lib), keep_order=True,
                      use_allin1=False, cache_dir=str(tmp_path / "cache"))
    assert "Mix order & seam quality" in text
    assert "Legend" in text
    for grade in ("A", "B", "C", "D"):
        if grade in text:
            break
    else:
        raise AssertionError("no seam grade found in report output")
