import random
from aidj.styles import select_style, STYLES, PairFeatures


def feats(**kw):
    base = dict(bpm_ok=True, camelot_dist=0, energy_out=0.6, energy_in=0.6)
    base.update(kw)
    return PairFeatures(**base)


def rng():
    return random.Random(42)


def test_compatible_pair_prefers_bass_swap():
    picks = {select_style(feats(), prev_style=None, vibe=None,
                          rng=random.Random(s)).name for s in range(20)}
    assert "bass_swap" in picks
    assert picks != {"echo_out"}  # fallback is not the only outcome


def test_clashing_bpm_never_beatmatched():
    for s in range(20):
        st = select_style(feats(bpm_ok=False), None, None, random.Random(s))
        assert st.beatmatched is False


def test_high_energy_clash_can_slam():
    picks = {select_style(feats(bpm_ok=False, energy_out=0.9, energy_in=0.9),
                          None, None, random.Random(s)).name for s in range(30)}
    assert "slam_cut" in picks


def test_low_energy_can_ambient_fade():
    picks = {select_style(feats(energy_out=0.2, energy_in=0.2),
                          None, None, random.Random(s)).name for s in range(30)}
    assert "ambient_fade" in picks


def test_no_repeat():
    for s in range(30):
        st = select_style(feats(), prev_style="bass_swap", vibe=None,
                          rng=random.Random(s))
        assert st.name != "bass_swap"


def test_seeded_reproducible():
    a = select_style(feats(), None, "party", rng()).name
    b = select_style(feats(), None, "party", rng()).name
    assert a == b


def test_all_styles_have_bar_choices():
    for st in STYLES.values():
        assert st.bar_choices, st.name


def test_vibe_shifts_distribution():
    lows = feats(energy_out=0.2, energy_in=0.2)
    chill = sum(select_style(lows, None, "chill", random.Random(s)).name == "ambient_fade"
                for s in range(200))
    party = sum(select_style(lows, None, "party", random.Random(s)).name == "ambient_fade"
                for s in range(200))
    assert chill > party
