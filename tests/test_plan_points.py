from aidj.models import Section, TrackAnalysis
from aidj.plan import phrase_boundaries, pick_exit, pick_entry


def analysis(sections, n_beats=256, spb=0.5):
    beats = [i * spb for i in range(n_beats)]
    return TrackAnalysis(
        path="t.wav", tempo=60.0 / spb, beats=beats, downbeats=beats[::4],
        sections=sections, key="C major", camelot="8B",
        energy=[0.5] * n_beats, duration=n_beats * spb,
    )


def test_phrase_boundaries_every_8_bars():
    a = analysis([Section("verse", 0, 128)])
    pbs = phrase_boundaries(a.downbeats)
    # downbeats every 2 s, phrases every 8 bars -> every 16 s
    assert pbs[:3] == [0.0, 16.0, 32.0]


def test_exit_snaps_to_phrase_at_or_before_last_chorus_end():
    secs = [Section("intro", 0, 8), Section("verse", 8, 40),
            Section("chorus", 40, 70), Section("outro", 70, 128)]
    a = analysis(secs)
    exit_t = pick_exit(a)
    assert exit_t <= 70.0                 # never past the chorus end
    assert exit_t in phrase_boundaries(a.downbeats)  # always on the phrase grid
    assert exit_t == 64.0                 # greatest phrase boundary <= 70


def test_exit_without_chorus_uses_track_end():
    a = analysis([Section("verse", 0, 128)])
    assert pick_exit(a) == 112.0          # greatest phrase boundary <= 128


def test_entry_first_downbeat_after_intro():
    secs = [Section("intro", 0, 9), Section("verse", 9, 128)]
    a = analysis(secs)
    assert pick_entry(a) == 10.0          # first downbeat >= 9 (downbeats every 2 s)


def test_entry_no_intro_starts_at_first_downbeat():
    a = analysis([Section("verse", 0, 128)])
    assert pick_entry(a) == 0.0


def test_entry_whole_track_intro_falls_back_to_first_downbeat():
    a = analysis([Section("intro", 0, 128)])
    assert pick_entry(a) == 0.0
