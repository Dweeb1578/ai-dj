from __future__ import annotations
from aidj.models import TrackAnalysis

BARS_PER_PHRASE = 8
_EXIT_LABELS = ("chorus", "drop")
_EPS = 0.05  # seconds of tolerance when comparing times


def phrase_boundaries(downbeats: list[float],
                      bars_per_phrase: int = BARS_PER_PHRASE) -> list[float]:
    """Phrase grid anchored at the first downbeat."""
    return downbeats[::bars_per_phrase]


def pick_exit(a: TrackAnalysis) -> float:
    """Greatest phrase boundary at/before the end of the last chorus/drop
    (or track end if no such section). Never exits mid-phrase."""
    target = a.duration
    for s in reversed(a.sections):
        if s.label.lower() in _EXIT_LABELS:
            target = s.end
            break
    cands = [p for p in phrase_boundaries(a.downbeats) if p <= target + _EPS]
    return cands[-1] if cands else target


def pick_entry(a: TrackAnalysis) -> float:
    """First downbeat at/after the end of an opening intro section
    (track start if there is no intro)."""
    after = 0.0
    if a.sections and a.sections[0].label.lower() == "intro":
        after = a.sections[0].end
    for d in a.downbeats:
        if d >= after - _EPS:
            return d
    # degenerate analysis (e.g. intro spans whole track): enter at first downbeat
    return a.downbeats[0] if a.downbeats else 0.0
