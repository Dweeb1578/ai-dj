import json
from aidj.models import Section, TrackAnalysis, Transition, MixPlan


def make_analysis(path="t.wav", tempo=120.0):
    n_beats = 64
    beats = [i * 0.5 for i in range(n_beats)]            # 120 BPM -> 0.5s/beat
    downbeats = beats[::4]                                # 4/4
    return TrackAnalysis(
        path=path, tempo=tempo, beats=beats, downbeats=downbeats,
        sections=[Section("intro", 0.0, 4.0), Section("chorus", 4.0, 28.0)],
        key="C major", camelot="8B",
        energy=[0.5] * 64, duration=32.0,
    )


def test_analysis_json_roundtrip():
    a = make_analysis()
    a2 = TrackAnalysis.from_json(json.loads(json.dumps(a.to_json())))
    assert a2 == a


def test_mixplan_json_roundtrip():
    t = Transition(from_idx=0, to_idx=1, style="bass_swap",
                   exit_time=28.0, entry_time=4.0, length_bars=16,
                   overlap_seconds=32.0, stretch_ratio=1.02)
    p = MixPlan(order=[0, 1], tracks=["a.wav", "b.wav"], transitions=[t])
    p2 = MixPlan.from_json(json.loads(json.dumps(p.to_json())))
    assert p2 == p


def test_seam_energy_windows():
    a = make_analysis()                      # energy = [0.5]*64
    a.energy = [0.2] * 34 + [0.8] * 30       # tail window (30 samples @0.5s = 15s) all 0.8
    assert a.seam_energy_tail() == 0.8
    assert a.seam_energy_head() == 0.2


def test_seam_energy_short_and_empty():
    a = make_analysis()
    a.energy = [0.4, 0.6]                    # shorter than the 15 s window
    assert a.seam_energy_tail() == 0.5
    assert a.seam_energy_head() == 0.5
    a.energy = []
    assert a.seam_energy_tail() == 0.5       # documented default
    assert a.seam_energy_head() == 0.5
