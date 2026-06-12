from __future__ import annotations
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Style:
    name: str
    beatmatched: bool
    bar_choices: tuple[int, ...]  # transition length options, in bars


@dataclass(frozen=True)
class PairFeatures:
    bpm_ok: bool        # within stretch cap (after half/double-time)
    camelot_dist: int
    energy_out: float   # outgoing tail seam energy 0..1
    energy_in: float    # incoming head seam energy 0..1
    bpm_stretch: float = 1.0  # half/double-aware bpm ratio (>=1) between the pair


# bar_choices for blend styles (bass_swap, filter_sweep, ambient_fade) are
# capped at 16 bars: with beat-grids that aren't neural-quality, long unsynced
# overlaps over A's outro / B's intro turn to mush. echo_out/slam_cut are cuts
# and unaffected.
STYLES: dict[str, Style] = {
    "bass_swap":    Style("bass_swap", beatmatched=True,  bar_choices=(8, 16)),
    "filter_sweep": Style("filter_sweep", beatmatched=True, bar_choices=(8, 16)),
    "echo_out":     Style("echo_out", beatmatched=False, bar_choices=(2,)),
    "slam_cut":     Style("slam_cut", beatmatched=False, bar_choices=(0,)),
    "ambient_fade": Style("ambient_fade", beatmatched=False, bar_choices=(8, 16)),
    "acapella_in":     Style("acapella_in", beatmatched=True, bar_choices=(8, 16)),
    "instrumental_in": Style("instrumental_in", beatmatched=True, bar_choices=(8, 16)),
}

HIGH, LOW = 0.6, 0.35


def _weights(f: PairFeatures, vibe: str | None) -> dict[str, float]:
    w: dict[str, float] = {"echo_out": 0.5}  # always-available safe fallback
    if f.bpm_ok and f.camelot_dist <= 1:
        w["bass_swap"] = 3.0
    if f.bpm_stretch <= 1.25 and f.camelot_dist <= 3:
        w["acapella_in"] = 4.0
        w["instrumental_in"] = 4.0
    if f.bpm_ok:
        w["filter_sweep"] = 2.0
    if not f.bpm_ok:
        w["echo_out"] = 2.0
        if f.energy_out >= HIGH and f.energy_in >= HIGH:
            w["slam_cut"] = 2.0
    if f.energy_out <= LOW and f.energy_in <= LOW:
        w["ambient_fade"] = 2.0
    if vibe == "chill":
        for k, m in (("bass_swap", 1.5), ("ambient_fade", 1.5), ("slam_cut", 0.5),
                     ("instrumental_in", 1.25)):
            if k in w:
                w[k] *= m
    elif vibe == "party":
        for k, m in (("slam_cut", 1.5), ("filter_sweep", 1.5), ("ambient_fade", 0.5),
                     ("acapella_in", 1.25)):
            if k in w:
                w[k] *= m
    return w


def select_style(f: PairFeatures, prev_style: str | None, vibe: str | None,
                 rng: random.Random) -> Style:
    w = _weights(f, vibe)
    if prev_style in w and len(w) > 1:
        del w[prev_style]          # spec: no two consecutive same styles
    names = sorted(w)              # sorted for seed reproducibility
    pick = rng.choices(names, weights=[w[n] for n in names], k=1)[0]
    return STYLES[pick]
