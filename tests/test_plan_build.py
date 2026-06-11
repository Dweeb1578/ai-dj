from aidj.models import Section, TrackAnalysis
from aidj.plan import order_tracks, build_mix_plan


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


def test_order_groups_compatible_neighbours():
    tracks = [analysis("a", 128, "8B"), analysis("b", 174, "2B"),
              analysis("c", 126, "8A")]
    order = order_tracks(tracks)
    assert order[0] == 0                    # always starts from first track
    assert order[1] == 2                    # c is far more compatible than b


def test_build_plan_shape_and_constraints():
    tracks = [analysis("a", 128, "8B"), analysis("b", 126, "8A"),
              analysis("c", 100, "5A")]
    plan = build_mix_plan(tracks, keep_order=False, vibe=None, seed=7)
    assert len(plan.transitions) == 2
    for t in plan.transitions:
        assert 1.0 / 1.08 <= t.stretch_ratio <= 1.08
        assert t.overlap_seconds >= 0
        assert t.exit_time - t.overlap_seconds >= 0   # material exists
    styles = [t.style for t in plan.transitions]
    assert styles[0] != styles[1]                     # no-repeat rule


def test_keep_order_respected():
    tracks = [analysis("a", 128, "8B"), analysis("b", 174, "2B"),
              analysis("c", 126, "8A")]
    plan = build_mix_plan(tracks, keep_order=True, vibe=None, seed=7)
    assert plan.order == [0, 1, 2]


def test_seed_reproducible():
    tracks = [analysis("a", 128, "8B"), analysis("b", 126, "8A")]
    p1 = build_mix_plan(tracks, keep_order=True, vibe=None, seed=3)
    p2 = build_mix_plan(tracks, keep_order=True, vibe=None, seed=3)
    assert p1 == p2


def test_empty_and_single_track():
    assert order_tracks([]) == []
    tracks = [analysis("a", 128, "8B")]
    assert order_tracks(tracks) == [0]
    plan = build_mix_plan(tracks, keep_order=False, vibe=None, seed=0)
    assert plan.order == [0]
    assert plan.transitions == []


def test_no_transition_consumes_material_before_playback_start():
    # short middle track with long intro: entry is late, exit comes early
    spb = 60.0 / 128.0
    short = TrackAnalysis(
        path="mid", tempo=128.0,
        beats=[i * spb for i in range(128)],
        downbeats=[i * spb for i in range(0, 128, 4)],
        sections=[Section("intro", 0, 40 * spb),
                  Section("chorus", 40 * spb, 96 * spb)],
        key="C major", camelot="8B", energy=[0.6] * 64,
        duration=128 * spb,
    )
    tracks = [analysis("a", 128, "8B"), short, analysis("c", 126, "8A")]
    for seed in range(10):
        plan = build_mix_plan(tracks, keep_order=True, vibe=None, seed=seed)
        t1, t2 = plan.transitions
        play_start_mid = t1.entry_time + t1.overlap_seconds
        assert t2.exit_time - t2.overlap_seconds >= play_start_mid - 1e-6


def test_beatless_track_does_not_crash():
    t = analysis("a", 128, "8B")
    beatless = TrackAnalysis(
        path="drone", tempo=0.0, beats=[], downbeats=[],
        sections=[Section("verse", 0, 60)], key="C major", camelot="8B",
        energy=[0.3] * 120, duration=60.0,
    )
    plan = build_mix_plan([t, beatless, analysis("c", 126, "8A")],
                          keep_order=True, vibe=None, seed=0)
    assert len(plan.transitions) == 2
    for tr in plan.transitions:
        assert tr.overlap_seconds >= 0
