from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from aidj.compat import (bpm_compatible, bpm_ratio, camelot_distance,
                         pair_score, STEM_STRETCH_CAP)
from aidj.models import TrackAnalysis
from aidj.plan import order_tracks

ENERGY_CLIFF = 0.4


@dataclass
class SeamGrade:
    from_idx: int
    to_idx: int
    grade: str        # A | B | C | D
    reason: str       # human-readable, plain English, no jargon walls


def _display_name(path: str) -> str:
    return Path(path).stem


def grade_pair(a: TrackAnalysis, b: TrackAnalysis) -> SeamGrade:
    """A = tight beatmatched blend possible (bpm within 8%, keys adjacent)
       B = stem-swap territory (bpm within 25% half/double-aware, camelot <= 3)
       C = only cuts/echo-outs will work (tempo or key hostile)
       D = hostile on multiple axes AND energy cliff -- will always sound
           like a hard switch, consider not putting these adjacent"""
    ratio = bpm_ratio(a.tempo, b.tempo)
    cam_dist = camelot_distance(a.camelot, b.camelot)
    energy_gap = abs(a.seam_energy_tail() - b.seam_energy_head())

    bpm_hostile = ratio > STEM_STRETCH_CAP
    key_hostile = cam_dist > 3

    pct = round((ratio - 1.0) * 100)
    bpm_phrase = f"tempos {a.tempo:.1f} vs {b.tempo:.1f}"
    if a.tempo > 0 and b.tempo > 0:
        bpm_phrase += f" ({pct}% apart even allowing half-time)"
    key_phrase = f"keys {a.key} vs {b.key}"

    if bpm_compatible(a.tempo, b.tempo) and cam_dist <= 1:
        reason = (f"{bpm_phrase} within 8% and {key_phrase} "
                  f"({'identical' if cam_dist == 0 else 'adjacent'}) "
                  f"-- a tight beatmatched blend is possible.")
        return SeamGrade(0, 0, "A", reason)

    if ratio <= STEM_STRETCH_CAP and cam_dist <= 3:
        reason = (f"{bpm_phrase} ok with vocal/beat stretch and "
                  f"{key_phrase} ({cam_dist} step{'s' if cam_dist != 1 else ''} "
                  f"apart) -- stem-swap blends will work.")
        return SeamGrade(0, 0, "B", reason)

    if bpm_hostile and key_hostile:
        reason = (f"{bpm_phrase} and {key_phrase} clash -- only a hard cut "
                  f"or echo fade will work here.")
        return SeamGrade(0, 0, "D", reason)

    # exactly one axis hostile
    if (bpm_hostile or key_hostile) and energy_gap > ENERGY_CLIFF:
        if bpm_hostile:
            reason = (f"{bpm_phrase} -- tempo is hostile, and the energy "
                      f"also drops sharply ({a.seam_energy_tail():.2f} -> "
                      f"{b.seam_energy_head():.2f}) -- will always sound "
                      f"like a hard switch.")
        else:
            reason = (f"{key_phrase} clash ({cam_dist} steps apart), and the "
                      f"energy also drops sharply ({a.seam_energy_tail():.2f} "
                      f"-> {b.seam_energy_head():.2f}) -- will always sound "
                      f"like a hard switch.")
        return SeamGrade(0, 0, "D", reason)

    if bpm_hostile:
        reason = (f"{bpm_phrase} -- too far apart for any stretch, but "
                  f"{key_phrase} are close enough -- only a cut or echo-out "
                  f"will work here.")
    else:
        reason = (f"{bpm_phrase}, but {key_phrase} clash ({cam_dist} steps "
                  f"apart) -- only a cut or echo-out will work here.")
    return SeamGrade(0, 0, "C", reason)


def _grade_seam(tracks: list[TrackAnalysis], i: int, j: int) -> SeamGrade:
    g = grade_pair(tracks[i], tracks[j])
    return SeamGrade(from_idx=i, to_idx=j, grade=g.grade, reason=g.reason)


@dataclass
class MixReport:
    order: list[int]
    seams: list[SeamGrade]
    problem_tracks: list[tuple[int, str]]   # (track_idx, why)


def build_report(tracks: list[TrackAnalysis], keep_order: bool = False) -> MixReport:
    order = list(range(len(tracks))) if keep_order else order_tracks(tracks)
    seams = [_grade_seam(tracks, i, j) for i, j in zip(order, order[1:])]

    # map each track index to the grades of the seam(s) touching it
    seams_for: dict[int, list[SeamGrade]] = {idx: [] for idx in order}
    for s in seams:
        seams_for[s.from_idx].append(s)
        seams_for[s.to_idx].append(s)

    problem: list[tuple[int, str]] = []
    flagged: set[int] = set()

    for pos, idx in enumerate(order):
        touching = seams_for[idx]
        is_end = pos == 0 or pos == len(order) - 1
        grades = [s.grade for s in touching]
        bad = False
        if is_end:
            bad = any(g == "D" for g in grades)
        else:
            bad = len(grades) == 2 and all(g in ("C", "D") for g in grades)
        if bad:
            name = _display_name(tracks[idx].path)
            tempo = tracks[idx].tempo
            others = [tracks[k].tempo for k in range(len(tracks)) if k != idx]
            lo = min(others) if others else tempo
            hi = max(others) if others else tempo

            # work out whether the problem is mostly tempo, mostly key, or
            # both, by checking this track's bpm/camelot against the rest
            bpm_clash = others and not all(
                bpm_compatible(tempo, o, cap=STEM_STRETCH_CAP) for o in others)
            others_cam = [tracks[k].camelot for k in range(len(tracks)) if k != idx]
            key_clash = others_cam and not all(
                camelot_distance(tracks[idx].camelot, c) <= 3 for c in others_cam)

            seams_word = "both its seams are" if len(grades) == 2 else "its seam is"
            grade_word = f"grade {'/'.join(sorted(set(grades)))}"

            if bpm_clash and not key_clash:
                why = (f'"{name}" is a misfit here ({tempo:.0f} BPM vs '
                      f'~{lo:.0f}-{hi:.0f} rest) -- {seams_word} {grade_word}. '
                      f"Swapping it for something closer to "
                      f"~{lo:.0f}-{hi:.0f} BPM would lift the whole mix.")
            elif key_clash and not bpm_clash:
                why = (f'"{name}" is a misfit here -- its key ({tracks[idx].key}) '
                      f"clashes with the rest of the playlist -- {seams_word} "
                      f"{grade_word}. Swapping it for something in a "
                      f"compatible key would lift the whole mix.")
            else:
                why = (f'"{name}" is a misfit here ({tempo:.0f} BPM vs '
                      f'~{lo:.0f}-{hi:.0f} rest, key {tracks[idx].key}) -- '
                      f"{seams_word} {grade_word}. Swapping it for something "
                      f"closer to the rest of the playlist would lift the "
                      f"whole mix.")
            problem.append((idx, why))
            flagged.add(idx)

    # global misfit: mean pair_score vs all others > 1.5x playlist median
    n = len(tracks)
    if n > 2:
        means = []
        for i in range(n):
            scores = [pair_score(tracks[i].tempo, tracks[j].tempo,
                                 tracks[i].camelot, tracks[j].camelot,
                                 tracks[i].seam_energy_tail(),
                                 tracks[j].seam_energy_head())
                     for j in range(n) if j != i]
            means.append(sum(scores) / len(scores))
        sorted_means = sorted(means)
        mid = n // 2
        if n % 2 == 1:
            median = sorted_means[mid]
        else:
            median = (sorted_means[mid - 1] + sorted_means[mid]) / 2.0
        if median > 0:
            for i in range(n):
                if i in flagged:
                    continue
                if means[i] > 1.5 * median:
                    name = _display_name(tracks[i].path)
                    why = (f'"{name}" is a global misfit -- on average it '
                          f"clashes with the rest of this playlist far more "
                          f"than other tracks do. Consider swapping it out.")
                    problem.append((i, why))
                    flagged.add(i)

    return MixReport(order=order, seams=seams, problem_tracks=problem)


_LEGEND = ("Legend: A tight beatmatch . B vocal/beat-swap blends . "
          "C cuts & echo fades only . D hard switch")


def format_report(report: MixReport, tracks: list[TrackAnalysis]) -> str:
    lines: list[str] = ["Mix order & seam quality:"]
    seam_by_pair = {(s.from_idx, s.to_idx): s for s in report.seams}

    for pos, idx in enumerate(report.order):
        name = _display_name(tracks[idx].path)
        lines.append(f"  {pos + 1}. {name}")
        if pos < len(report.order) - 1:
            nxt = report.order[pos + 1]
            s = seam_by_pair[(idx, nxt)]
            short_reason = s.reason.split(" -- ")[0]
            lines.append(f"       -- {s.grade}  {short_reason}")

    lines.append("")
    lines.append("Heads-up:")
    if report.problem_tracks:
        for _, why in report.problem_tracks:
            lines.append(f"  - {why}")
    else:
        lines.append("  - No problem tracks found -- this playlist mixes cleanly.")

    lines.append("")
    lines.append(_LEGEND)
    return "\n".join(lines)
