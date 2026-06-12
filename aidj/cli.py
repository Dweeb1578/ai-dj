from __future__ import annotations
import argparse
import json
import shutil
from datetime import date
from pathlib import Path

from aidj.acquire import acquire_playlist, list_local_dir
from aidj.analyze import analyze_track
from aidj.plan import build_mix_plan, build_mix_plan_scored
from aidj.render import export_mp3, render_mix
from aidj.report import build_report, format_report, grade_pair


def _resolve_tracks(source: str, use_allin1: bool = True,
                    cache_dir: str = "cache/analysis"):
    """Acquire/list the source's tracks and run analysis on each.
    Shared by run_mix and run_report."""
    if Path(source).is_dir():
        files = list_local_dir(source)
    else:
        files = acquire_playlist(source)
    if len(files) < 2:
        raise RuntimeError("Need at least 2 tracks to mix.")

    print(f"Analyzing {len(files)} tracks (cached after first run)...")
    analyses = [analyze_track(str(f), cache_dir=cache_dir,
                              use_allin1=use_allin1) for f in files]
    return analyses


def run_mix(source: str, out_dir: str = "out", vibe: str | None = None,
            keep_order: bool = False, preview: bool = False,
            publish: bool = False, seed: int = 0,
            use_allin1: bool = True, mp3: bool = True,
            cache_dir: str = "cache/analysis", candidates: int = 3) -> str:
    analyses = _resolve_tracks(source, use_allin1=use_allin1, cache_dir=cache_dir)

    if candidates > 1:
        plan = build_mix_plan_scored(analyses, keep_order=keep_order, vibe=vibe,
                                     seed=seed, candidates=candidates)
    else:
        plan = build_mix_plan(analyses, keep_order=keep_order, vibe=vibe,
                              seed=seed)

    print("Mix plan:")
    for n, t in enumerate(plan.transitions, start=1):
        a = analyses[t.from_idx]
        b = analyses[t.to_idx]
        grade = grade_pair(a, b).grade
        name_a = Path(a.path).stem
        name_b = Path(b.path).stem
        print(f"  seam {n}/{len(plan.transitions)}: {name_a} -> {name_b}  "
              f"[{t.style}, grade {grade}]")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan.to_json(), indent=2))

    wav = str(out / "mix.wav")
    print("Rendering...")
    render_mix(plan, out_path=wav, preview=preview)

    final = wav
    if mp3 and shutil.which("ffmpeg"):
        final = str(out / "mix.mp3")
        export_mp3(wav, final)
        Path(wav).unlink()

    if publish:
        from aidj.publish import make_client, publish_order
        ids = _spotify_ids_for(plan)
        if ids:
            publish_order(make_client(),
                          f"DJ Mix · {Path(source).stem} · {date.today()}",
                          ids)
        else:
            print("No Spotify track ids available (local source) — "
                  "skipping publish.")
    print(f"Done: {final}")
    return final


def run_report(source: str, keep_order: bool = False,
              use_allin1: bool = True,
              cache_dir: str = "cache/analysis") -> str:
    analyses = _resolve_tracks(source, use_allin1=use_allin1, cache_dir=cache_dir)
    report = build_report(analyses, keep_order=keep_order)
    text = format_report(report, analyses)
    print(text)
    return text


def _spotify_ids_for(plan) -> list[str]:
    """Track ids come from acquire metadata when the source was a playlist.
    A1 minimal: publish only works when library/metadata.json maps ids->paths
    (spotdl playlist sources); local-folder mixes have no ids."""
    meta = Path("library/metadata.json")
    if not meta.exists():
        return []
    m = json.loads(meta.read_text())
    by_path = {v: k for k, v in m.items()}
    return [by_path[p] for i in plan.order
            if (p := plan.tracks[i]) in by_path]


def main() -> None:
    ap = argparse.ArgumentParser(prog="aidj")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mix = sub.add_parser("mix", help="mix a playlist or local folder")
    mix.add_argument("source", help="Spotify playlist URL or local folder")
    mix.add_argument("--vibe", choices=["chill", "party"], default=None)
    mix.add_argument("--keep-order", action="store_true")
    mix.add_argument("--preview", action="store_true",
                     help="render only ±15 s around each transition")
    mix.add_argument("--publish", action="store_true",
                     help="push reordered playlist to your Spotify")
    mix.add_argument("--seed", type=int, default=0)
    mix.add_argument("--no-allin1", action="store_true",
                     help="force classical analysis (no torch needed)")
    mix.add_argument("--out", default="out")
    mix.add_argument("--candidates", type=int, default=3,
                     help="per-seam candidate transitions to render and "
                          "score (1 = old fast path, no scoring)")

    report = sub.add_parser("report", help="mixability report for a playlist "
                                            "or local folder (no rendering)")
    report.add_argument("source", help="Spotify playlist URL or local folder")
    report.add_argument("--keep-order", action="store_true")
    report.add_argument("--no-allin1", action="store_true",
                        help="force classical analysis (no torch needed)")

    a = ap.parse_args()
    if a.cmd == "report":
        run_report(a.source, keep_order=a.keep_order,
                   use_allin1=not a.no_allin1)
        return
    run_mix(a.source, out_dir=a.out, vibe=a.vibe, keep_order=a.keep_order,
            preview=a.preview, publish=a.publish, seed=a.seed,
            use_allin1=not a.no_allin1, candidates=a.candidates)


if __name__ == "__main__":
    main()
