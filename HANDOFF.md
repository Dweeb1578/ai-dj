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
`out\fullmix5\mix.mp3` (seed 4): 1 acapella_in (X's & O's → I Saw Your Face),
rest ambient_fade/echo_outs — classical tempo errors still gate most pairs.
Neural tempos should unlock stem styles + bass_swap broadly.

### Next levers (in order)
1. Neural analyses land → re-render → user listen (the real eval vs Spotify).
2. Key detection is still ours (K-S chroma) — if camelot still misgates after
   neural tempi, consider beat-synced chroma or essentia key.
3. A2 candidate-transition auto-scoring (generate 2-3 plans/seam, rank with
   objective raters — spectral continuity, beat alignment, loudness smoothness).
4. Phase B live player.

Constraints: weak laptop — no local training; heavy inference → Kaggle.
