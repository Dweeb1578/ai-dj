# AI DJ — Design Spec (Phase A1)

**Date:** 2026-06-12
**Status:** Approved by Vrishab (design discussion 2026-06-12)
**Project root:** `D:\Projects\ai-dj`

## 1. Problem & Goal

Spotify's AI DJ transitions are bad in two specific ways: it exits songs at
dumb points (mid-phrase, mid-chorus) and it uses the same transition
treatment every time. We are building an AI DJ that fixes both:

1. **Structure-aware transition picking** — exit and entry points chosen
   from real musical structure (sections, phrases, downbeats), never
   mid-phrase.
2. **Varied, automatic transition rendering** — a library of real DJ
   transition styles (bass-swap blends, filter sweeps, echo-outs, slam
   cuts, ambient fades), auto-selected per track pair. No two consecutive
   transitions use the same style.

**Target user:** normal listeners (including us) who do not know music
tech. Zero required configuration. It just sounds good.

## 2. Scope

### Phase A1 (this spec)
Offline mix renderer. One command:

```
aidj mix <spotify-playlist-url> [--vibe chill|party] [--keep-order] [--publish] [--preview]
```

Outputs:
- `out/<playlist>/mix.mp3` (or `.flac`) — one continuous mixed file
- `out/<playlist>/cues.json` — timestamps for every track start and
  transition (track, style, start/end sample)
- with `--publish`: a new playlist "DJ Mix · <name> · <date>" on the
  user's Spotify account in the AI-chosen order
- with `--preview`: a short file containing only ±15 s around each
  transition, for fast auditioning

### Later phases (designed-for, not built in A1)
- **A2 — quality upgrades:** Demucs stem separation (vocal-over-
  instrumental overlaps, isolated bass swaps); candidate-transition
  auto-scoring (see §8).
- **B — live player:** same plan engine, streaming renderer with
  lookahead, skip button = "transition now". A1's renderer must keep
  plan execution separable from file output to enable this.

### Non-goals
- No user-facing DSP knobs (no EQ/crossfade settings). `--vibe` is the
  only taste control.
- No uploading mixed audio to Spotify (the API cannot accept audio; only
  the reordered playlist is pushed).
- No real-time anything in A1.

## 3. Architecture — five isolated stages

```
playlist URL
   │
   ▼
[1 acquire]  spotdl → local audio files + metadata.json
   │
   ▼
[2 analyze]  per-track: sections, beats/downbeats, tempo, key, energy
   │          → cached JSON keyed by file hash
   ▼
[3 plan]     pair compatibility → ordering → per-pair transition plans
   │          → plan.json
   ▼
[4 render]   execute plans with DSP → mix file + cues.json
   │
   ▼
[5 publish]  (optional) reordered playlist → Spotify account
```

Each stage is a separate module with a JSON contract on each side, so any
stage can be re-run, swapped, or tested alone. Stages 2–4 never call the
network.

### 3.1 Acquire (`aidj/acquire.py`)
- Primary backend: **spotdl** — reads Spotify playlist metadata, downloads
  the official audio-only match from YouTube Music.
- Optional later backend: Zotify (direct Spotify rip, Premium account,
  user's own ToS risk) behind the same interface:
  `acquire(playlist_url) -> list[TrackFile]`.
- Failed downloads: warn, skip track, continue. Never abort the mix.
- Library location: `library/` inside the project, filenames slugged,
  `metadata.json` maps Spotify track id → file path + title/artist.

### 3.2 Analyze (`aidj/analyze.py`)
- Primary: **All-In-One (allin1)** neural model → section labels
  (intro/verse/chorus/bridge/outro), beat & downbeat grid, tempo.
- Key detection: librosa chroma + Krumhansl–Schmuckler template matching
  → key + Camelot wheel position.
- Energy: short-window RMS curve, normalized.
- Output per track: `cache/analysis/<sha1-of-file>.json` containing
  `{tempo, beats[], downbeats[], sections[{label,start,end}], key,
  camelot, energy[], duration}`.
- **Caching:** hash-keyed, analyze-once (pattern carried from VoiceMOS
  encoder cache). **Resumable:** analysis loop writes per-track, so a
  crash at track 37/50 resumes where it left off (pattern carried from
  the chunk-resumable UTMOSv2 runner).
- **Fallback:** if allin1 is unavailable or errors on a track, classical
  segmentation (librosa beat tracking + spectral-novelty section
  boundaries, sections labeled by energy heuristics). The plan stage
  consumes the same JSON either way and never knows the difference.

### 3.3 Plan (`aidj/plan.py`) — the brain
- **Pair compatibility score** for every track pair:
  - BPM distance (allowing half/double-time equivalence)
  - key relationship on the Camelot wheel (same/adjacent = good)
  - energy match at the seam (outgoing tail energy vs incoming head)
- **Ordering:** greedy nearest-neighbor walk over the compatibility
  matrix starting from the first track (skipped with `--keep-order`).
- **Per-pair transition plan:**
  - *Exit point:* last phrase boundary of the final chorus/outro —
    snapped to an 8- or 16-bar boundary on the downbeat grid. Never
    mid-phrase, never abandoning a chorus partway.
  - *Entry point:* first downbeat after the intro (or track start for
    cold opens), also phrase-snapped.
  - *Style + length:* from the style table (§4) via selection rules,
    with a no-repeat constraint (style ≠ previous style) and a seeded
    RNG for tie-breaking so a given playlist+seed is reproducible.
- Output: `plan.json` — ordered track list + one transition object per
  seam `{from, to, style, exit_sample, entry_sample, length_bars,
  tempo_ramp}`. This file is the contract that later enables
  per-transition overrides and the live player.

### 3.4 Render (`aidj/render.py`) — the hands
- DSP toolkit (numpy/scipy/soundfile):
  - **Beatmatching:** gradual tempo ramp via Rubber Band time-stretch
    (pyrubberband; Windows binary available). Stretch capped at **±8%**
    — beyond that, the planner must choose a non-beatmatched style.
  - **EQ bass-swap:** 3-band shelving automation — outgoing low band
    ducks as incoming low band rises across the overlap.
  - **Filter sweep:** time-automated low-pass/high-pass on the outgoing
    or incoming track.
  - **Echo-out:** outgoing track gated into a tempo-synced delay tail.
  - **Gain envelopes:** equal-power crossfade curves.
  - **Loudness matching:** per-track EBU R128 normalization
    (pyloudnorm) so no track blasts or whispers relative to neighbors.
- Output: single file (MP3 via ffmpeg, FLAC optional) + `cues.json`.
- `--preview` mode renders only ±15 s around each seam, concatenated
  with 1 s silence gaps — the primary listening-iteration tool.
- Renderer is a pure function of `plan.json` + audio files: no analysis,
  no network. (This separation is what Phase B reuses.)

### 3.5 Publish (`aidj/publish.py`)
- spotipy OAuth (user grants playlist-modify scope once; token cached).
- Creates "DJ Mix · <playlist name> · <YYYY-MM-DD>" with tracks in the
  planner's order. Skips tracks that failed acquisition.

## 4. Transition style library (auto-selected)

| Style | Selection condition |
|---|---|
| Long beatmatched bass-swap blend (16–32 bars) | BPM within 8% (after half/double-time), Camelot same/adjacent |
| Filter-sweep blend (8–16 bars) | BPM within 8%, key mismatch or texture clash |
| Echo-out cut | BPM gap > 8% — outgoing dissolves into delay tail, incoming enters clean on its downbeat |
| Slam cut on downbeat | Both seam energies high and BPM gap > 8% |
| Ambient long fade | Both seam energies low (chill/slow material) |

`--vibe chill` biases toward longer blends/fades; `--vibe party` toward
tighter blends and slam cuts. Bias = weights on the selection rules, not
new styles.

## 5. Error handling

| Failure | Behavior |
|---|---|
| Track download fails | Warn, skip, continue |
| allin1 missing/crashes | Classical fallback segmentation per track |
| Pair too hostile to blend | Safe echo-out fade (always available, never ugly) |
| Stretch needed > ±8% | Planner forbidden from beatmatched styles for that pair |
| Crash mid-analysis | Resume from per-track cache |
| ffmpeg missing | Degrade gracefully: keep WAV output, skip MP3 export |
| rubberband missing | Degrade gracefully: librosa time-stretch fallback (with warning) |

## 6. Testing

- **Planner unit tests** on synthetic analysis fixtures: phrase-boundary
  snapping, ±8% stretch cap respected, no-repeat style constraint,
  `--keep-order` honored, half/double-time BPM matching.
- **DSP signal tests** on synthetic inputs (click tracks, tones): beat
  alignment across seams within ±10 ms; no loudness discontinuity
  > 1.5 dB at seams; equal-power crossfade sums correctly.
- **End-to-end smoke test:** 3 short local test tracks → mix renders,
  cues.json valid, durations consistent.
- **Listening loop:** `--preview` mode is the human evaluation tool;
  objective auto-scoring arrives in A2 (§8).

## 7. Dependencies & risks

- Python 3.11. Core: numpy, scipy, soundfile, librosa, pyloudnorm,
  pyrubberband (+ Rubber Band CLI), ffmpeg, spotdl, spotipy, torch,
  allin1.
- **Risk: allin1 on Windows** — its NATTEN dependency sometimes needs a
  manual build. Mitigation: the classical fallback in §3.2 keeps the
  whole pipeline functional; worst case allin1 runs in WSL or on Kaggle
  (API access already working) and only the analysis JSONs cross over.
- **Risk: audio acquisition ToS** — spotdl pulls from YouTube Music;
  Zotify violates Spotify ToS. Personal use only; user's informed choice.
- **Hardware constraint: this laptop is weak — no training, and heavy
  GPU inference may be slow.** No stage in this design trains anything;
  allin1/Demucs are pretrained, inference-only. Analysis runs on CPU
  (slow but cached once per track); if a big playlist makes that
  painful, the analysis stage offloads to Kaggle (API access already
  working from VoiceMOS) and only the per-track JSONs come back. DSP
  rendering is pure CPU numpy and fast everywhere.

## 8. Carried-over learnings from VoiceMOS

1. **Hash-keyed model-output caching** (encoder cache pattern) → §3.2.
2. **Chunk-resumable batch processing** (UTMOSv2 runner pattern) → §3.2.
3. **Ensemble-of-cheap-raters methodology** — VoiceMOS showed
   rank-averaging weak quality raters beats any single rater. A2 will
   generate 2–3 candidate transitions per seam and rank them with cheap
   objective raters (spectral continuity across the seam, beat-grid
   alignment error, loudness smoothness). Speech MOS models themselves
   (DNSMOS/NISQA) do not transfer to music and will not be used.
4. **HANDOFF.md discipline** for cross-session continuity.

## 9. Module layout

```
ai-dj/
├── aidj/
│   ├── acquire.py
│   ├── analyze.py
│   ├── plan.py
│   ├── render.py
│   ├── publish.py
│   ├── styles.py        # transition style definitions + selection rules
│   ├── dsp.py           # stretch, EQ, filters, delay, crossfade primitives
│   └── cli.py
├── tests/
├── cache/analysis/      # gitignored
├── library/             # gitignored
├── out/                 # gitignored
└── docs/superpowers/specs/
```
