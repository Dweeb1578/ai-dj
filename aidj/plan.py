from __future__ import annotations
import random

from aidj.compat import (bpm_compatible, bpm_ratio, camelot_distance, pair_score,
                         stretch_ratio, STRETCH_CAP, STEM_STRETCH_CAP)
from aidj.models import MixPlan, Transition, TrackAnalysis
from aidj.styles import PairFeatures, select_style

BARS_PER_PHRASE = 8
_EXIT_LABELS = ("chorus", "drop")
_EPS = 0.05  # seconds of tolerance when comparing times
CUT_STYLES = {"slam_cut", "echo_out"}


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


def _score(a: TrackAnalysis, b: TrackAnalysis) -> float:
    return pair_score(a.tempo, b.tempo, a.camelot, b.camelot,
                      a.seam_energy_tail(), b.seam_energy_head())


def order_tracks(tracks: list[TrackAnalysis]) -> list[int]:
    """Greedy nearest-neighbour walk over pair scores, starting at track 0."""
    if not tracks:
        return []
    remaining = set(range(1, len(tracks)))
    order = [0]
    while remaining:
        cur = order[-1]
        nxt = min(remaining, key=lambda j: _score(tracks[cur], tracks[j]))
        order.append(nxt)
        remaining.remove(nxt)
    return order


def build_mix_plan(tracks: list[TrackAnalysis], keep_order: bool,
                   vibe: str | None, seed: int = 0) -> MixPlan:
    rng = random.Random(seed)
    order = list(range(len(tracks))) if keep_order else order_tracks(tracks)
    plan = MixPlan(order=order, tracks=[t.path for t in tracks])

    prev_style: str | None = None
    play_start = 0.0   # seconds into the current outgoing track where playback begins
    for i, j in zip(order, order[1:]):
        a, b = tracks[i], tracks[j]
        f = PairFeatures(
            bpm_ok=bpm_compatible(a.tempo, b.tempo),
            camelot_dist=camelot_distance(a.camelot, b.camelot),
            energy_out=a.seam_energy_tail(),
            energy_in=b.seam_energy_head(),
            bpm_stretch=bpm_ratio(a.tempo, b.tempo),
        )
        style = select_style(f, prev_style, vibe, rng)
        bars = rng.choice(style.bar_choices)
        exit_t = pick_exit(a)
        body_start = pick_entry(b)   # B's post-intro downbeat
        spb = 60.0 / a.tempo if a.tempo > 0 else 0.5  # beatless: assume 120 BPM
        if style.name in CUT_STYLES:
            entry_t = body_start
            overlap = bars * 4 * spb
            # echo region must exist in A before exit, and play_start must precede it
            overlap = min(overlap, max(0.0, exit_t - play_start),
                          max(0.0, b.duration - entry_t - 1.0))
        elif style.name == "instrumental_in":
            # Pre-exit overlap: B's instrumental slides in under A's last
            # bars (before exit_t), so B's vocals/body arrive exactly at
            # exit_t. Region is A's [exit_t-ov, exit_t] x B's [entry, entry+ov].
            overlap = bars * 4 * spb
            # the pre-exit region must exist in A after play_start
            overlap = min(overlap, max(0.0, exit_t - play_start),
                          max(0.0, b.duration - 1.0))
            overlap = max(0.0, overlap)
            entry_t = max(0.0, body_start - overlap)
        else:
            # Blend A's outro (material after exit_t) under B's intro (material
            # before body_start), so B's body lands right as the blend ends.
            outro_avail = max(0.0, a.duration - exit_t)
            intro_avail = body_start
            min_blend = 4 * spb  # never below 4 beats
            overlap = bars * 4 * spb
            overlap = min(overlap, outro_avail, max(intro_avail, min_blend),
                          max(0.0, b.duration - 1.0))
            overlap = max(0.0, overlap)
            entry_t = max(0.0, body_start - overlap)
        # safety: B's playback must not start past B's own exit point
        overlap = min(overlap, max(0.0, pick_exit(b) - entry_t))
        play_start_next = entry_t + overlap   # where track b's playback effectively begins
        ratio = 1.0
        if style.name in ("acapella_in", "instrumental_in") and f.bpm_stretch <= 1.25:
            ratio = stretch_ratio(a.tempo, b.tempo)
            ratio = max(1.0 / STEM_STRETCH_CAP, min(STEM_STRETCH_CAP, ratio))
        elif style.beatmatched and f.bpm_ok:
            ratio = stretch_ratio(a.tempo, b.tempo)
            ratio = max(1.0 / STRETCH_CAP, min(STRETCH_CAP, ratio))
        plan.transitions.append(Transition(
            from_idx=i, to_idx=j, style=style.name,
            exit_time=exit_t, entry_time=entry_t, length_bars=bars,
            overlap_seconds=overlap, stretch_ratio=ratio,
        ))
        prev_style = style.name
        play_start = play_start_next
    return plan
