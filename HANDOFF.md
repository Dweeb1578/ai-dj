# HANDOFF

Spec: docs/superpowers/specs/2026-06-12-ai-dj-design.md
Plan: docs/superpowers/plans/2026-06-12-ai-dj-phase-a1.md

## Status (2026-06-12)

Phase A1 complete + major post-listen iteration. Suite: 64 passed, 1 deselected
(slow demucs test, run with `-m slow`).

### Listening feedback → fixes shipped
1. "Cut songs by 90%" → user heard the `--preview` seam-reel, not the mix.
   Full mixes live in `out\fullmix*/`.
2. "Transitions exit at dumb points, blends are mush" → blend architecture
   reworked: A plays FULL through its phrase-snapped exit; blend = A's outro
   under B's intro; B's body lands at blend end. Blend lengths capped 8-16 bars.
3. "Just crossfades, no connection" → stem-swap transitions via Demucs
   (installed, works on CPU ~12 s per 3 s region, npz-cached in cache/stems/):
   - `acapella_in`: A's instrumental keeps rolling, B's vocals ride on top.
   - `instrumental_in`: B's beat slides under A's still-playing vocals.
   Crossfade fallback on any demucs failure. Gates loosened (bpm ratio <=1.25
   half/double-aware, camelot <=3, stem stretch cap 1.25) because classical
   tempo/key estimates made every real pair fail the tight +-8% gate.

### Toolchain
- Rubber Band 4.0 CLI bundled in .venv\Scripts; time_stretch self-adds it to
  PATH (no activation needed). No more librosa-stretch warnings.
- spotdl invoked via `sys.executable -m spotdl` (works without venv activation).
- mp3 read OK (libsndfile 1.2.2); ffmpeg on PATH.

### In flight: Kaggle neural analysis offload
- allin1 won't build locally (madmom/NATTEN vs Python 3.14/no C toolchain).
- Dataset `dweeby/aidj-tracks` (the 6 library songs) uploaded.
- Kernel `dweeby/aidj-allin1-analyze` pushed & RUNNING (GPU). Notebook:
  kaggle/allin1-analyze.ipynb writes aidj-schema JSONs keyed by file sha1.
- When done: `python -m kaggle kernels output dweeby/aidj-allin1-analyze -p kaggle_out`,
  copy kaggle_out/cache_analysis/*.json → cache/analysis/, re-render
  (cache hit by hash; --no-allin1 flag becomes irrelevant for cached tracks).
- Auth: KAGGLE_API_TOKEN env var set from the `key` field of ~/.kaggle/kaggle.json
  (file-auth 403s; HANDOFF of VoiceMOS documents the same).

### Current best mix
`out\fullmix_neural\mix.mp3` (seed 4, --candidates 3): madmom neural
analyses (Kaggle kernel v4 — madmom-only; allin1/NATTEN unbuildable, SSL +
wheel-matrix dead ends) fixed the half-time tempo error (New Person 152→75.9)
and gave true downbeat grids. Plan: instrumental_in 16 bars, slam_cut,
acapella_in 8 bars, 2 echo_outs. A2 candidate scoring shipped
(aidj/score.py, build_mix_plan_scored, --candidates N, default 3).

### Objective comparison vs Spotify-style baseline (2026-06-12)
`scripts/compare_vs_baseline.py` renders the same tracks/order with
structure-blind fixed 12 s crossfades (Spotify-automix-style) and scores
both mixes' seams: aidj wins 3/3 raters on seam-average (loudness
smoothness -11.5 vs -12.3, spectral continuity -5.6 vs -9.3, beat
alignment 0.35 vs 0.28). Caveat: raters are the same ones the candidate
scorer optimizes (selection circularity); subjective verdict = user's ears.

### Next levers (in order)
1. User seam-by-seam verdict on fullmix_neural (the real eval vs Spotify).
2. Key detection is still ours (K-S chroma) — if camelot still misgates,
   consider beat-synced chroma or essentia key.
3. Phase B live player.

Constraints: weak laptop — no local training; heavy inference → Kaggle.
