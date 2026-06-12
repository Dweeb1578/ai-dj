"""Comparative evaluation: aidj's scored mix vs a Spotify-automix-style
baseline (fixed 12 s equal-power crossfade at track end, no structure
awareness) on the same tracks in the same order.

Each seam (+-15 s) is scored with aidj's objective raters. Caveat reported
alongside results: the scored mix was *optimized* under these raters, so
this is evidence of objectively smoother/tighter seams, not a substitute
for human preference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from aidj.models import MixPlan, Transition
from aidj.render import SR, render_mix
from aidj.score import RATERS

CROSSFADE_S = 12.0          # Spotify automix-style fixed fade
WINDOW_S = 15.0


def baseline_plan(plan: MixPlan) -> MixPlan:
    """Same tracks, same order; every transition replaced by a fixed
    12 s end-of-track crossfade (entry at 0) — structure-blind."""
    out = MixPlan(order=list(plan.order), tracks=list(plan.tracks))
    for t in plan.transitions:
        info = sf.info(plan.tracks[t.from_idx])
        dur = info.frames / info.samplerate
        out.transitions.append(Transition(
            from_idx=t.from_idx, to_idx=t.to_idx, style="ambient_fade",
            exit_time=max(0.0, dur - CROSSFADE_S), entry_time=0.0,
            length_bars=0, overlap_seconds=CROSSFADE_S, stretch_ratio=1.0,
        ))
    return out


def seam_scores(mix_path: str, cues: dict) -> list[list[float]]:
    rows = []
    info = sf.info(mix_path)
    for tr in cues["transitions"]:
        s = tr["mix_time"]
        a = max(0, int((s - WINDOW_S) * SR))
        b = min(info.frames, int((s + WINDOW_S) * SR))
        win, _ = sf.read(mix_path, start=a, frames=b - a,
                         dtype="float32", always_2d=True)
        rows.append([float(r(win)) for r in RATERS])
    return rows


def main() -> None:
    neural_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "out/fullmix_neural")
    plan = MixPlan.from_json(json.loads((neural_dir / "plan.json").read_text()))

    base_dir = Path("out/baseline_spotify_style")
    base_dir.mkdir(parents=True, exist_ok=True)
    base_wav = str(base_dir / "mix.wav")
    print("Rendering structure-blind baseline (fixed 12 s crossfades)...")
    base_cues = render_mix(baseline_plan(plan), out_path=base_wav)

    aidj_mix = str(neural_dir / "mix.mp3")
    aidj_cues = json.loads((neural_dir / "mix.cues.json").read_text())

    ours = np.array(seam_scores(aidj_mix, aidj_cues))
    base = np.array(seam_scores(base_wav, base_cues))

    names = [r.__name__ for r in RATERS]
    print(f"\n{'rater':24s} {'aidj':>10s} {'baseline':>10s}  winner")
    wins = 0
    for j, n in enumerate(names):
        a, b = ours[:, j].mean(), base[:, j].mean()
        w = "aidj" if a > b else "baseline"
        wins += a > b
        print(f"{n:24s} {a:10.3f} {b:10.3f}  {w}")
    per_seam = (ours > base).mean(axis=1)
    print(f"\nper-seam rater wins for aidj: "
          f"{[f'{p:.0%}' for p in per_seam]}")
    print(f"aidj wins {wins}/{len(names)} raters on seam-average")


if __name__ == "__main__":
    main()
