import pytest
from aidj.compat import (key_to_camelot, camelot_distance, bpm_ratio,
                         bpm_compatible, stretch_ratio, pair_score)


def test_camelot_mapping():
    assert key_to_camelot("C major") == "8B"
    assert key_to_camelot("A minor") == "8A"
    assert key_to_camelot("C# minor") == "12A"   # enharmonic of Db minor


def test_camelot_distance():
    assert camelot_distance("8B", "8B") == 0
    assert camelot_distance("8B", "8A") == 1     # relative major/minor
    assert camelot_distance("8B", "9B") == 1     # adjacent
    assert camelot_distance("8B", "2B") == 6     # opposite side


def test_bpm_half_double_time():
    assert bpm_ratio(170.0, 85.0) == pytest.approx(1.0)   # double time match
    assert bpm_compatible(128.0, 130.0)
    assert not bpm_compatible(95.0, 174.0)


def test_stretch_ratio_direction():
    # incoming 125 must speed up to match outgoing 128 -> ratio > 1
    assert stretch_ratio(outgoing_bpm=128.0, incoming_bpm=125.0) > 1.0
    assert stretch_ratio(128.0, 128.0) == pytest.approx(1.0)


def test_pair_score_ordering():
    # perfectly compatible pair scores lower than hostile pair
    good = pair_score(bpm_a=128, bpm_b=126, cam_a="8B", cam_b="8A",
                      energy_a=0.7, energy_b=0.7)
    bad = pair_score(bpm_a=95, bpm_b=174, cam_a="8B", cam_b="2B",
                     energy_a=0.9, energy_b=0.2)
    assert good < bad


def test_zero_bpm_is_incompatible_not_crash():
    import math
    assert bpm_ratio(0.0, 120.0) == math.inf
    assert not bpm_compatible(0.0, 120.0)
    assert stretch_ratio(0.0, 120.0) == 1.0


def test_bad_key_raises_value_error():
    with pytest.raises(ValueError):
        key_to_camelot("X major")
    with pytest.raises(ValueError):
        key_to_camelot("C")
