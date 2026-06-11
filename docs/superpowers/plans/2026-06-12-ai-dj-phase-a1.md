# AI DJ Phase A1 (Offline Mix Renderer) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A CLI (`aidj mix <playlist-url-or-dir>`) that turns a Spotify playlist (or a local folder of audio) into one continuous, DJ-style mixed audio file with structure-aware transition points and varied, auto-selected transition styles.

**Architecture:** Five isolated stages with JSON contracts: acquire (spotdl) → analyze (allin1 with classical librosa fallback, hash-keyed cache) → plan (compatibility scoring, ordering, phrase-snapped exit/entry, style selection) → render (pure DSP, streaming write) → publish (spotipy, optional). Planner and DSP are pure functions, fully unit-testable without audio downloads.

**Tech Stack:** Python 3.11, numpy/scipy/soundfile/librosa/pyloudnorm core; pyrubberband+ffmpeg as external tools; spotdl/spotipy/allin1 as optional extras (weak laptop: no training, CPU-first; allin1 can run on Kaggle and only JSONs come back).

**Spec:** `docs/superpowers/specs/2026-06-12-ai-dj-design.md`

**Conventions used throughout:**
- All times in **seconds** (floats) in JSON contracts; converted to samples only inside `render.py`.
- Audio in memory: `np.ndarray` shape `(n_samples, 2)` float32, sample rate 44100.
- Run all commands from repo root `D:\Projects\ai-dj` with the venv active.

---

### Task 0: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `aidj/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/test_scaffold.py`

- [ ] **Step 1: Create venv and pyproject**

```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
```

`pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "aidj"
version = "0.1.0"
description = "AI DJ: structure-aware playlist mixing"
requires-python = ">=3.11"
dependencies = [
    "numpy",
    "scipy",
    "soundfile",
    "librosa",
    "pyloudnorm",
    "soxr",
]

[project.optional-dependencies]
dev = ["pytest"]
dl = ["spotdl"]
spotify = ["spotipy"]
ml = ["allin1"]
stretch = ["pyrubberband"]

[project.scripts]
aidj = "aidj.cli:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`aidj/__init__.py`:

```python
__version__ = "0.1.0"
```

`tests/__init__.py`: empty file.

- [ ] **Step 2: Write trivial import test**

`tests/test_scaffold.py`:

```python
def test_package_imports():
    import aidj
    assert aidj.__version__
```

- [ ] **Step 3: Install and run**

Run: `pip install -e .[dev]` then `pytest -q`
Expected: `1 passed`

- [ ] **Step 4: Commit**

```powershell
git add pyproject.toml aidj tests
git commit -m "chore: scaffold aidj package"
```

---

### Task 1: Data models (`aidj/models.py`)

The JSON contracts between stages. Everything downstream depends on these names — do not rename later.

**Files:**
- Create: `aidj/models.py`
- Test: `tests/test_models.py`

- [ ] **Step 1: Write failing test**

`tests/test_models.py`:

```python
import json
from aidj.models import Section, TrackAnalysis, Transition, MixPlan


def make_analysis(path="t.wav", tempo=120.0):
    n_beats = 64
    beats = [i * 0.5 for i in range(n_beats)]            # 120 BPM -> 0.5s/beat
    downbeats = beats[::4]                                # 4/4
    return TrackAnalysis(
        path=path, tempo=tempo, beats=beats, downbeats=downbeats,
        sections=[Section("intro", 0.0, 4.0), Section("chorus", 4.0, 28.0)],
        key="C major", camelot="8B",
        energy=[0.5] * 64, duration=32.0,
    )


def test_analysis_json_roundtrip():
    a = make_analysis()
    a2 = TrackAnalysis.from_json(json.loads(json.dumps(a.to_json())))
    assert a2 == a


def test_mixplan_json_roundtrip():
    t = Transition(from_idx=0, to_idx=1, style="bass_swap",
                   exit_time=28.0, entry_time=4.0, length_bars=16,
                   overlap_seconds=32.0, stretch_ratio=1.02)
    p = MixPlan(order=[0, 1], tracks=["a.wav", "b.wav"], transitions=[t])
    p2 = MixPlan.from_json(json.loads(json.dumps(p.to_json())))
    assert p2 == p
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_models.py -q`
Expected: FAIL (`ModuleNotFoundError: aidj.models`)

- [ ] **Step 3: Implement**

`aidj/models.py`:

```python
from __future__ import annotations
from dataclasses import dataclass, field, asdict


@dataclass
class Section:
    label: str      # intro|verse|chorus|bridge|outro|drop|unknown
    start: float    # seconds
    end: float


@dataclass
class TrackAnalysis:
    path: str
    tempo: float
    beats: list[float]
    downbeats: list[float]
    sections: list[Section]
    key: str            # e.g. "C major"
    camelot: str        # e.g. "8B"
    energy: list[float] # normalized 0..1, one value per 0.5 s window
    duration: float

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "TrackAnalysis":
        d = dict(d)
        d["sections"] = [Section(**s) for s in d["sections"]]
        return cls(**d)

    def seam_energy_tail(self, seconds: float = 15.0) -> float:
        n = max(1, int(seconds / 0.5))
        return float(sum(self.energy[-n:]) / len(self.energy[-n:])) if self.energy else 0.5

    def seam_energy_head(self, seconds: float = 15.0) -> float:
        n = max(1, int(seconds / 0.5))
        return float(sum(self.energy[:n]) / len(self.energy[:n])) if self.energy else 0.5


@dataclass
class Transition:
    from_idx: int          # index into MixPlan.tracks
    to_idx: int
    style: str             # see styles.py STYLES
    exit_time: float       # seconds in outgoing track where it ends
    entry_time: float      # seconds in incoming track where it starts
    length_bars: int
    overlap_seconds: float # 0 for slam cuts
    stretch_ratio: float   # applied to incoming head; 1.0 = none


@dataclass
class MixPlan:
    order: list[int]            # permutation of track indices
    tracks: list[str]           # file paths, original indexing
    transitions: list[Transition] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "MixPlan":
        d = dict(d)
        d["transitions"] = [Transition(**t) for t in d["transitions"]]
        return cls(**d)
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_models.py -q`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```powershell
git add aidj/models.py tests/test_models.py
git commit -m "feat: data models for analysis and mix plan JSON contracts"
```

---

### Task 2: Musical compatibility utils (`aidj/compat.py`)

Camelot wheel, BPM matching with half/double time, pair scoring. Pure math, no audio.

**Files:**
- Create: `aidj/compat.py`
- Test: `tests/test_compat.py`

- [ ] **Step 1: Write failing tests**

`tests/test_compat.py`:

```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_compat.py -q`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement**

`aidj/compat.py`:

```python
from __future__ import annotations
import math

_ALIAS = {"C#": "Db", "D#": "Eb", "G#": "Ab", "A#": "Bb", "Gb": "F#"}

_CAMELOT = {
    ("B", "major"): "1B", ("F#", "major"): "2B", ("Db", "major"): "3B",
    ("Ab", "major"): "4B", ("Eb", "major"): "5B", ("Bb", "major"): "6B",
    ("F", "major"): "7B", ("C", "major"): "8B", ("G", "major"): "9B",
    ("D", "major"): "10B", ("A", "major"): "11B", ("E", "major"): "12B",
    ("Ab", "minor"): "1A", ("Eb", "minor"): "2A", ("Bb", "minor"): "3A",
    ("F", "minor"): "4A", ("C", "minor"): "5A", ("G", "minor"): "6A",
    ("D", "minor"): "7A", ("A", "minor"): "8A", ("E", "minor"): "9A",
    ("B", "minor"): "10A", ("F#", "minor"): "11A", ("Db", "minor"): "12A",
}

STRETCH_CAP = 1.08  # spec: ±8 %


def key_to_camelot(key: str) -> str:
    pitch, mode = key.split()
    pitch = _ALIAS.get(pitch, pitch)
    return _CAMELOT[(pitch, mode.lower())]


def camelot_distance(a: str, b: str) -> int:
    na, la = int(a[:-1]), a[-1]
    nb, lb = int(b[:-1]), b[-1]
    ring = min((na - nb) % 12, (nb - na) % 12)
    return ring + (0 if la == lb else 1)


def bpm_ratio(a: float, b: float) -> float:
    """Best tempo ratio (>=1) allowing half/double-time equivalence."""
    best = min(abs(math.log(a * m / b)) for m in (0.5, 1.0, 2.0))
    return math.exp(best)


def bpm_compatible(a: float, b: float, cap: float = STRETCH_CAP) -> bool:
    return bpm_ratio(a, b) <= cap


def stretch_ratio(outgoing_bpm: float, incoming_bpm: float) -> float:
    """Time-stretch ratio for the incoming head so its beats land on the
    outgoing grid. >1 = speed up. Uses the half/double multiple closest
    to the outgoing tempo."""
    m = min((0.5, 1.0, 2.0),
            key=lambda m: abs(math.log(incoming_bpm * m / outgoing_bpm)))
    return outgoing_bpm / (incoming_bpm * m)


def pair_score(bpm_a: float, bpm_b: float, cam_a: str, cam_b: str,
               energy_a: float, energy_b: float) -> float:
    """Lower = more mixable. bpm term is 1.0 exactly at the stretch cap."""
    bpm_term = math.log(bpm_ratio(bpm_a, bpm_b)) / math.log(STRETCH_CAP)
    key_term = camelot_distance(cam_a, cam_b) / 3.0
    energy_term = abs(energy_a - energy_b)
    return bpm_term + key_term + energy_term
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_compat.py -q`
Expected: `5 passed`

- [ ] **Step 5: Commit**

```powershell
git add aidj/compat.py tests/test_compat.py
git commit -m "feat: camelot/bpm compatibility scoring"
```

---

### Task 3: Transition style selection (`aidj/styles.py`)

The style table from spec §4 as weighted rules + no-repeat constraint + vibe bias + seeded RNG.

**Files:**
- Create: `aidj/styles.py`
- Test: `tests/test_styles.py`

- [ ] **Step 1: Write failing tests**

`tests/test_styles.py`:

```python
import random
from aidj.styles import select_style, STYLES, PairFeatures


def feats(**kw):
    base = dict(bpm_ok=True, camelot_dist=0, energy_out=0.6, energy_in=0.6)
    base.update(kw)
    return PairFeatures(**base)


def rng():
    return random.Random(42)


def test_compatible_pair_prefers_bass_swap():
    picks = {select_style(feats(), prev_style=None, vibe=None,
                          rng=random.Random(s)).name for s in range(20)}
    assert "bass_swap" in picks
    assert "echo_out" not in picks or len(picks) > 1  # not stuck on fallback


def test_clashing_bpm_never_beatmatched():
    for s in range(20):
        st = select_style(feats(bpm_ok=False), None, None, random.Random(s))
        assert st.beatmatched is False


def test_high_energy_clash_can_slam():
    picks = {select_style(feats(bpm_ok=False, energy_out=0.9, energy_in=0.9),
                          None, None, random.Random(s)).name for s in range(30)}
    assert "slam_cut" in picks


def test_low_energy_can_ambient_fade():
    picks = {select_style(feats(energy_out=0.2, energy_in=0.2),
                          None, None, random.Random(s)).name for s in range(30)}
    assert "ambient_fade" in picks


def test_no_repeat():
    for s in range(30):
        st = select_style(feats(), prev_style="bass_swap", vibe=None,
                          rng=random.Random(s))
        assert st.name != "bass_swap"


def test_seeded_reproducible():
    a = select_style(feats(), None, "party", rng()).name
    b = select_style(feats(), None, "party", rng()).name
    assert a == b


def test_all_styles_have_bar_choices():
    for st in STYLES.values():
        assert st.bar_choices, st.name
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_styles.py -q`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement**

`aidj/styles.py`:

```python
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


STYLES: dict[str, Style] = {
    "bass_swap":    Style("bass_swap", beatmatched=True,  bar_choices=(16, 24, 32)),
    "filter_sweep": Style("filter_sweep", beatmatched=True, bar_choices=(8, 16)),
    "echo_out":     Style("echo_out", beatmatched=False, bar_choices=(2,)),
    "slam_cut":     Style("slam_cut", beatmatched=False, bar_choices=(0,)),
    "ambient_fade": Style("ambient_fade", beatmatched=False, bar_choices=(16, 32)),
}

HIGH, LOW = 0.6, 0.35


def _weights(f: PairFeatures, vibe: str | None) -> dict[str, float]:
    w: dict[str, float] = {"echo_out": 0.5}  # always-available safe fallback
    if f.bpm_ok and f.camelot_dist <= 1:
        w["bass_swap"] = 3.0
    if f.bpm_ok:
        w["filter_sweep"] = 2.0
    if not f.bpm_ok:
        w["echo_out"] = 2.0
        if f.energy_out >= HIGH and f.energy_in >= HIGH:
            w["slam_cut"] = 2.0
    if f.energy_out <= LOW and f.energy_in <= LOW:
        w["ambient_fade"] = 2.0
    if vibe == "chill":
        for k, m in (("bass_swap", 1.5), ("ambient_fade", 1.5), ("slam_cut", 0.5)):
            if k in w:
                w[k] *= m
    elif vibe == "party":
        for k, m in (("slam_cut", 1.5), ("filter_sweep", 1.5), ("ambient_fade", 0.5)):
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
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_styles.py -q`
Expected: `7 passed`

- [ ] **Step 5: Commit**

```powershell
git add aidj/styles.py tests/test_styles.py
git commit -m "feat: weighted transition style selection with no-repeat and vibe bias"
```

---

### Task 4: Exit/entry point picking (`aidj/plan.py`, part 1)

The Spotify-killer: phrase-snapped exit and entry points.

**Files:**
- Create: `aidj/plan.py`
- Test: `tests/test_plan_points.py`

- [ ] **Step 1: Write failing tests**

`tests/test_plan_points.py`:

```python
from aidj.models import Section, TrackAnalysis
from aidj.plan import phrase_boundaries, pick_exit, pick_entry


def analysis(sections, n_beats=256, spb=0.5):
    beats = [i * spb for i in range(n_beats)]
    return TrackAnalysis(
        path="t.wav", tempo=60.0 / spb, beats=beats, downbeats=beats[::4],
        sections=sections, key="C major", camelot="8B",
        energy=[0.5] * n_beats, duration=n_beats * spb,
    )


def test_phrase_boundaries_every_8_bars():
    a = analysis([Section("verse", 0, 128)])
    pbs = phrase_boundaries(a.downbeats)
    # downbeats every 2 s, phrases every 8 bars -> every 16 s
    assert pbs[:3] == [0.0, 16.0, 32.0]


def test_exit_snaps_to_phrase_at_or_before_last_chorus_end():
    secs = [Section("intro", 0, 8), Section("verse", 8, 40),
            Section("chorus", 40, 70), Section("outro", 70, 128)]
    a = analysis(secs)
    exit_t = pick_exit(a)
    assert exit_t <= 70.0                 # never past the chorus end
    assert exit_t in phrase_boundaries(a.downbeats)  # always on the phrase grid
    assert exit_t == 64.0                 # greatest phrase boundary <= 70


def test_exit_without_chorus_uses_track_end():
    a = analysis([Section("verse", 0, 128)])
    assert pick_exit(a) == 112.0          # greatest phrase boundary <= 128


def test_entry_first_downbeat_after_intro():
    secs = [Section("intro", 0, 9), Section("verse", 9, 128)]
    a = analysis(secs)
    assert pick_entry(a) == 10.0          # first downbeat >= 9 (downbeats every 2 s)


def test_entry_no_intro_starts_at_first_downbeat():
    a = analysis([Section("verse", 0, 128)])
    assert pick_entry(a) == 0.0
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_plan_points.py -q`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement**

`aidj/plan.py`:

```python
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
    return 0.0
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_plan_points.py -q`
Expected: `5 passed`

- [ ] **Step 5: Commit**

```powershell
git add aidj/plan.py tests/test_plan_points.py
git commit -m "feat: phrase-snapped exit/entry point picking"
```

---

### Task 5: Ordering + full mix planning (`aidj/plan.py`, part 2)

**Files:**
- Modify: `aidj/plan.py` (append)
- Test: `tests/test_plan_build.py`

- [ ] **Step 1: Write failing tests**

`tests/test_plan_build.py`:

```python
from aidj.models import Section, TrackAnalysis
from aidj.plan import order_tracks, build_mix_plan


def analysis(path, tempo, camelot, energy=0.6, n_beats=256):
    spb = 60.0 / tempo
    beats = [i * spb for i in range(n_beats)]
    return TrackAnalysis(
        path=path, tempo=tempo, beats=beats, downbeats=beats[::4],
        sections=[Section("intro", 0, 8 * spb),
                  Section("chorus", 8 * spb, (n_beats - 32) * spb)],
        key="C major", camelot=camelot,
        energy=[energy] * n_beats, duration=n_beats * spb,
    )


def test_order_groups_compatible_neighbours():
    tracks = [analysis("a", 128, "8B"), analysis("b", 174, "2B"),
              analysis("c", 126, "8A")]
    order = order_tracks(tracks)
    assert order[0] == 0                    # always starts from first track
    assert order[1] == 2                    # c is far more compatible than b


def test_build_plan_shape_and_constraints():
    tracks = [analysis("a", 128, "8B"), analysis("b", 126, "8A"),
              analysis("c", 100, "5A")]
    plan = build_mix_plan(tracks, keep_order=False, vibe=None, seed=7)
    assert len(plan.transitions) == 2
    for t in plan.transitions:
        assert 1.0 / 1.08 <= t.stretch_ratio <= 1.08
        assert t.overlap_seconds >= 0
        assert t.exit_time - t.overlap_seconds >= 0   # material exists
    styles = [t.style for t in plan.transitions]
    assert styles[0] != styles[1]                     # no-repeat rule


def test_keep_order_respected():
    tracks = [analysis("a", 128, "8B"), analysis("b", 174, "2B"),
              analysis("c", 126, "8A")]
    plan = build_mix_plan(tracks, keep_order=True, vibe=None, seed=7)
    assert plan.order == [0, 1, 2]


def test_seed_reproducible():
    tracks = [analysis("a", 128, "8B"), analysis("b", 126, "8A")]
    p1 = build_mix_plan(tracks, keep_order=True, vibe=None, seed=3)
    p2 = build_mix_plan(tracks, keep_order=True, vibe=None, seed=3)
    assert p1 == p2
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_plan_build.py -q`
Expected: FAIL (`ImportError: cannot import name 'order_tracks'`)

- [ ] **Step 3: Implement (append to `aidj/plan.py`)**

```python
import random

from aidj.compat import (bpm_compatible, pair_score, stretch_ratio,
                         STRETCH_CAP)
from aidj.models import MixPlan, Transition
from aidj.styles import PairFeatures, select_style


def _score(a: TrackAnalysis, b: TrackAnalysis) -> float:
    return pair_score(a.tempo, b.tempo, a.camelot, b.camelot,
                      a.seam_energy_tail(), b.seam_energy_head())


def order_tracks(tracks: list[TrackAnalysis]) -> list[int]:
    """Greedy nearest-neighbour walk over pair scores, starting at track 0."""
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
    for i, j in zip(order, order[1:]):
        a, b = tracks[i], tracks[j]
        f = PairFeatures(
            bpm_ok=bpm_compatible(a.tempo, b.tempo),
            camelot_dist=__import__("aidj.compat", fromlist=["camelot_distance"])
                         .camelot_distance(a.camelot, b.camelot),
            energy_out=a.seam_energy_tail(),
            energy_in=b.seam_energy_head(),
        )
        style = select_style(f, prev_style, vibe, rng)
        bars = rng.choice(style.bar_choices)
        exit_t, entry_t = pick_exit(a), pick_entry(b)
        overlap = bars * 4 * (60.0 / a.tempo)
        # clamp: outgoing must have material, incoming must have room
        overlap = min(overlap, exit_t, max(0.0, b.duration - entry_t - 1.0))
        ratio = 1.0
        if style.beatmatched and f.bpm_ok:
            ratio = stretch_ratio(a.tempo, b.tempo)
            ratio = max(1.0 / STRETCH_CAP, min(STRETCH_CAP, ratio))
        plan.transitions.append(Transition(
            from_idx=i, to_idx=j, style=style.name,
            exit_time=exit_t, entry_time=entry_t, length_bars=bars,
            overlap_seconds=overlap, stretch_ratio=ratio,
        ))
        prev_style = style.name
    return plan
```

Then clean up the ugly `__import__` by adding `camelot_distance` to the
existing `from aidj.compat import ...` line and using it directly:

```python
from aidj.compat import (bpm_compatible, camelot_distance, pair_score,
                         stretch_ratio, STRETCH_CAP)
...
            camelot_dist=camelot_distance(a.camelot, b.camelot),
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_plan_build.py tests/test_plan_points.py -q`
Expected: `9 passed`

- [ ] **Step 5: Commit**

```powershell
git add aidj/plan.py tests/test_plan_build.py
git commit -m "feat: greedy ordering and full transition planning"
```

---

### Task 6: DSP primitives, part 1 — crossfades and band split (`aidj/dsp.py`)

**Files:**
- Create: `aidj/dsp.py`
- Test: `tests/test_dsp_blend.py`

- [ ] **Step 1: Write failing tests**

`tests/test_dsp_blend.py`:

```python
import numpy as np
from aidj.dsp import equal_power_crossfade, split_bands

SR = 44100


def stereo(mono):
    return np.stack([mono, mono], axis=1).astype(np.float32)


def test_equal_power_crossfade_constant_energy():
    n = SR  # 1 s
    a = stereo(np.ones(n))
    b = stereo(np.ones(n))
    out = equal_power_crossfade(a, b)
    # crossfading identical unit signals keeps amplitude within ~1.5 dB of 1.0
    rms = np.sqrt(np.mean(out ** 2))
    assert 0.84 < rms < 1.19


def test_crossfade_endpoints():
    n = SR
    a = stereo(np.ones(n))
    b = stereo(np.zeros(n))
    out = equal_power_crossfade(a, b)
    assert out[0, 0] > 0.99      # starts as A
    assert abs(out[-1, 0]) < 0.01  # ends as B


def test_split_bands_reconstructs():
    rng = np.random.default_rng(0)
    x = stereo(rng.standard_normal(SR).astype(np.float32) * 0.1)
    low, high = split_bands(x, SR, crossover_hz=200.0)
    err = np.max(np.abs((low + high) - x))
    assert err < 0.02            # Linkwitz-Riley sums ~flat
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_dsp_blend.py -q`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement**

`aidj/dsp.py`:

```python
from __future__ import annotations
import numpy as np
from scipy.signal import butter, sosfilt


def equal_power_crossfade(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Blend two equal-length stereo arrays with equal-power curves."""
    n = min(len(a), len(b))
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)[:, None]
    return a[:n] * np.cos(t) + b[:n] * np.sin(t)


def split_bands(x: np.ndarray, sr: int,
                crossover_hz: float = 200.0) -> tuple[np.ndarray, np.ndarray]:
    """Linkwitz-Riley 4th-order split: (low, high) sum back ~flat."""
    sos_lo = butter(2, crossover_hz, btype="low", fs=sr, output="sos")
    sos_hi = butter(2, crossover_hz, btype="high", fs=sr, output="sos")
    low = sosfilt(sos_lo, sosfilt(sos_lo, x, axis=0), axis=0)
    high = sosfilt(sos_hi, sosfilt(sos_hi, x, axis=0), axis=0)
    # LR4 high-pass branch is inverted relative to low; flip so they sum flat
    return low.astype(np.float32), (-high).astype(np.float32)
```

Note for the engineer: the sign flip on the high branch is a property of
Linkwitz-Riley crossovers (the two 4th-order branches are 360° apart only
after inversion). The reconstruction test catches it if a refactor breaks
this.

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_dsp_blend.py -q`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```powershell
git add aidj/dsp.py tests/test_dsp_blend.py
git commit -m "feat: equal-power crossfade and LR4 band split"
```

---

### Task 7: DSP primitives, part 2 — echo, sweep, stretch, loudness (`aidj/dsp.py`)

**Files:**
- Modify: `aidj/dsp.py` (append)
- Test: `tests/test_dsp_fx.py`

- [ ] **Step 1: Write failing tests**

`tests/test_dsp_fx.py`:

```python
import numpy as np
from aidj.dsp import echo_tail, lowpass_sweep, time_stretch, loudness_normalize

SR = 44100


def stereo(mono):
    return np.stack([mono, mono], axis=1).astype(np.float32)


def test_echo_tail_extends_and_decays():
    x = stereo(np.ones(SR // 2) * 0.5)         # 0.5 s burst
    out = echo_tail(x, SR, delay_seconds=0.25, feedback=0.5, tail_repeats=4)
    assert len(out) == len(x) + 4 * int(0.25 * SR)
    tail = out[len(x):]
    assert np.max(np.abs(tail)) > 0.01          # echoes exist
    assert np.max(np.abs(tail[-int(0.25*SR):])) < np.max(np.abs(tail[:int(0.25*SR)]))


def test_lowpass_sweep_kills_highs_at_closed_end():
    t = np.arange(SR) / SR
    hi = stereo(np.sin(2 * np.pi * 8000 * t) * 0.5)
    out = lowpass_sweep(hi, SR, start_hz=18000.0, end_hz=200.0)
    head_rms = np.sqrt(np.mean(out[: SR // 10] ** 2))
    tail_rms = np.sqrt(np.mean(out[-SR // 10:] ** 2))
    assert tail_rms < head_rms * 0.2


def test_time_stretch_changes_length():
    x = stereo(np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1)
    out = time_stretch(x, SR, ratio=1.05)       # 5 % faster -> shorter
    assert abs(len(out) - SR / 1.05) < SR * 0.02


def test_loudness_normalize_hits_target():
    import pyloudnorm
    x = stereo(np.sin(2 * np.pi * 440 * np.arange(SR * 5) / SR) * 0.05)
    out = loudness_normalize(x, SR, target_lufs=-14.0)
    meter = pyloudnorm.Meter(SR)
    assert abs(meter.integrated_loudness(out.astype(np.float64)) - (-14.0)) < 1.0
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_dsp_fx.py -q`
Expected: FAIL (`ImportError`)

- [ ] **Step 3: Implement (append to `aidj/dsp.py`)**

```python
import warnings

import pyloudnorm


def echo_tail(x: np.ndarray, sr: int, delay_seconds: float = 0.25,
              feedback: float = 0.5, tail_repeats: int = 4) -> np.ndarray:
    """Feedback delay: returns x extended by tail_repeats echoes."""
    d = int(delay_seconds * sr)
    out = np.zeros((len(x) + tail_repeats * d, x.shape[1]), dtype=np.float32)
    out[: len(x)] = x
    for i in range(len(x) // d + tail_repeats):
        src = out[i * d:(i + 1) * d].copy() * feedback
        dst = out[(i + 1) * d:(i + 2) * d]
        dst[: len(src)] += src[: len(dst)]
    return out


def lowpass_sweep(x: np.ndarray, sr: int, start_hz: float,
                  end_hz: float, blocks: int = 32) -> np.ndarray:
    """Block-wise time-varying low-pass (log-spaced cutoff ramp)."""
    from scipy.signal import butter, sosfilt, sosfilt_zi
    cutoffs = np.geomspace(start_hz, end_hz, blocks)
    edges = np.linspace(0, len(x), blocks + 1, dtype=int)
    out = np.empty_like(x)
    zi = None
    for k in range(blocks):
        sos = butter(2, min(cutoffs[k], sr / 2 - 1), btype="low",
                     fs=sr, output="sos")
        if zi is None:
            zi = np.stack([sosfilt_zi(sos)] * x.shape[1], axis=-1) * 0.0
        seg, zi = sosfilt(sos, x[edges[k]:edges[k + 1]], axis=0, zi=zi)
        out[edges[k]:edges[k + 1]] = seg
    return out


def time_stretch(x: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    """ratio > 1 = faster/shorter. pyrubberband if available (better
    quality), librosa phase-vocoder fallback otherwise."""
    if abs(ratio - 1.0) < 1e-4:
        return x
    try:
        import pyrubberband
        return pyrubberband.time_stretch(x, sr, ratio).astype(np.float32)
    except Exception:
        warnings.warn("pyrubberband unavailable; using librosa fallback")
        import librosa
        chans = [librosa.effects.time_stretch(np.ascontiguousarray(x[:, c]),
                                              rate=ratio) for c in range(x.shape[1])]
        n = min(len(c) for c in chans)
        return np.stack([c[:n] for c in chans], axis=1).astype(np.float32)


def loudness_normalize(x: np.ndarray, sr: int,
                       target_lufs: float = -14.0) -> np.ndarray:
    meter = pyloudnorm.Meter(sr)
    lufs = meter.integrated_loudness(x.astype(np.float64))
    gain_db = target_lufs - lufs
    return (x * (10.0 ** (gain_db / 20.0))).astype(np.float32)
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_dsp_fx.py -q`
Expected: `4 passed` (with a pyrubberband warning if the Rubber Band CLI
isn't installed — that's the designed fallback, not a failure)

- [ ] **Step 5: Commit**

```powershell
git add aidj/dsp.py tests/test_dsp_fx.py
git commit -m "feat: echo tail, filter sweep, time stretch, loudness normalization"
```

---

### Task 8: Analyzer with classical fallback + cache (`aidj/analyze.py`)

**Files:**
- Create: `aidj/analyze.py`
- Test: `tests/test_analyze.py`

- [ ] **Step 1: Write failing tests**

`tests/test_analyze.py`:

```python
import numpy as np
import soundfile as sf
from aidj.analyze import analyze_track, detect_key

SR = 44100


def write_click_track(path, bpm=120.0, seconds=20.0):
    n = int(SR * seconds)
    x = np.zeros(n, dtype=np.float32)
    spb = int(SR * 60.0 / bpm)
    for i in range(0, n, spb):
        x[i:i + 200] = 0.9
    sf.write(path, np.stack([x, x], axis=1), SR)


def test_detect_key_c_major_triad():
    t = np.arange(SR * 3) / SR
    chord = sum(np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.0))
    key = detect_key(chord.astype(np.float32), SR)
    assert key == "C major"


def test_analyze_click_track_tempo_and_cache(tmp_path):
    wav = tmp_path / "click.wav"
    write_click_track(str(wav), bpm=120.0)
    cache = tmp_path / "cache"
    a = analyze_track(str(wav), cache_dir=str(cache), use_allin1=False)
    assert abs(a.tempo - 120.0) < 5.0 or abs(a.tempo - 60.0) < 3.0
    assert a.downbeats and a.sections and a.duration > 19
    # second call must hit the cache (no recompute): same object content
    a2 = analyze_track(str(wav), cache_dir=str(cache), use_allin1=False)
    assert a2 == a
    assert len(list(cache.glob("*.json"))) == 1
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_analyze.py -q`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement**

`aidj/analyze.py`:

```python
from __future__ import annotations
import hashlib
import json
import warnings
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from aidj.compat import key_to_camelot
from aidj.models import Section, TrackAnalysis

# Krumhansl-Schmuckler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                   2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                   2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_PITCHES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def detect_key(y: np.ndarray, sr: int) -> str:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best, best_key = -2.0, "C major"
    for shift in range(12):
        rolled = np.roll(chroma, -shift)
        for prof, mode in ((_MAJOR, "major"), (_MINOR, "minor")):
            c = float(np.corrcoef(rolled, prof)[0, 1])
            if c > best:
                best, best_key = c, f"{_PITCHES[shift]} {mode}"
    return best_key


def _file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _classical_analysis(path: str) -> TrackAnalysis:
    y, sr = librosa.load(path, sr=22050, mono=True)
    duration = len(y) / sr
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    downbeats = beats[::4]  # 4/4 assumption, anchored at first detected beat

    # Section boundaries from spectral novelty (agglomerative on chroma)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    k = max(2, min(8, int(duration // 30)))
    bounds = librosa.segment.agglomerative(chroma, k)
    times = librosa.frames_to_time(bounds, sr=sr).tolist() + [duration]

    # Label sections by relative energy: loudest 35 % -> chorus,
    # first -> intro, last -> outro, rest -> verse
    rms = librosa.feature.rms(y=y)[0]
    rms_t = librosa.frames_to_time(np.arange(len(rms)), sr=sr)
    sections = []
    seg_energy = []
    for s, e in zip(times, times[1:]):
        m = rms[(rms_t >= s) & (rms_t < e)]
        seg_energy.append(float(m.mean()) if len(m) else 0.0)
    thresh = np.quantile(seg_energy, 0.65) if seg_energy else 0.0
    for idx, (s, e) in enumerate(zip(times, times[1:])):
        if idx == 0:
            label = "intro"
        elif idx == len(times) - 2:
            label = "outro"
        elif seg_energy[idx] >= thresh:
            label = "chorus"
        else:
            label = "verse"
        sections.append(Section(label, float(s), float(e)))

    # Energy curve: RMS per 0.5 s, normalized by 95th percentile
    hop = int(0.5 * sr)
    energy = [float(np.sqrt(np.mean(y[i:i + hop] ** 2)))
              for i in range(0, len(y), hop)]
    p95 = np.percentile(energy, 95) or 1.0
    energy = [min(1.0, e / p95) for e in energy]

    key = detect_key(y, sr)
    return TrackAnalysis(
        path=path, tempo=tempo, beats=beats, downbeats=downbeats,
        sections=sections, key=key, camelot=key_to_camelot(key),
        energy=energy, duration=duration,
    )


def _allin1_analysis(path: str) -> TrackAnalysis:
    import allin1
    r = allin1.analyze(path)
    y, sr = librosa.load(path, sr=22050, mono=True)
    duration = len(y) / sr
    hop = int(0.5 * sr)
    energy = [float(np.sqrt(np.mean(y[i:i + hop] ** 2)))
              for i in range(0, len(y), hop)]
    p95 = np.percentile(energy, 95) or 1.0
    energy = [min(1.0, e / p95) for e in energy]
    key = detect_key(y, sr)
    return TrackAnalysis(
        path=path, tempo=float(r.bpm),
        beats=[float(b) for b in r.beats],
        downbeats=[float(d) for d in r.downbeats],
        sections=[Section(s.label, float(s.start), float(s.end))
                  for s in r.segments],
        key=key, camelot=key_to_camelot(key),
        energy=energy, duration=duration,
    )


def analyze_track(path: str, cache_dir: str = "cache/analysis",
                  use_allin1: bool = True) -> TrackAnalysis:
    """Analyze one track; hash-keyed cache means each file is analyzed once.
    Resumable across crashes because the cache is written per track."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache / f"{_file_sha1(path)}.json"
    if entry.exists():
        d = json.loads(entry.read_text())
        d["path"] = path  # file may have moved; hash identity holds
        return TrackAnalysis.from_json(d)
    if use_allin1:
        try:
            a = _allin1_analysis(path)
        except Exception as e:  # noqa: BLE001 - any allin1 failure -> fallback
            warnings.warn(f"allin1 failed ({e!r}); classical fallback")
            a = _classical_analysis(path)
    else:
        a = _classical_analysis(path)
    entry.write_text(json.dumps(a.to_json()))
    return a
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_analyze.py -q`
Expected: `2 passed` (first run downloads no models — allin1 is off in tests)

- [ ] **Step 5: Commit**

```powershell
git add aidj/analyze.py tests/test_analyze.py
git commit -m "feat: track analyzer with classical fallback and hash-keyed cache"
```

---

### Task 9: Renderer (`aidj/render.py`)

Pure function of `MixPlan` + audio files → mix file + `cues.json`. Streaming
write so an hour-long mix never sits fully in RAM (weak laptop).

**Files:**
- Create: `aidj/render.py`
- Test: `tests/test_render.py`

- [ ] **Step 1: Write failing tests**

`tests/test_render.py`:

```python
import json
import numpy as np
import soundfile as sf
from aidj.models import MixPlan, Transition
from aidj.render import render_mix

SR = 44100


def write_tone(path, freq, seconds=30.0, amp=0.2):
    t = np.arange(int(SR * seconds)) / SR
    x = (np.sin(2 * np.pi * freq * t) * amp).astype(np.float32)
    sf.write(path, np.stack([x, x], axis=1), SR)


def two_track_plan(a, b, style="bass_swap", overlap=4.0):
    return MixPlan(
        order=[0, 1], tracks=[a, b],
        transitions=[Transition(
            from_idx=0, to_idx=1, style=style,
            exit_time=24.0, entry_time=2.0, length_bars=8,
            overlap_seconds=overlap, stretch_ratio=1.0)],
    )


def test_render_duration_and_cues(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 660.0)
    out = str(tmp_path / "mix.wav")
    cues = render_mix(two_track_plan(a, b), out_path=out, preview=False)
    info = sf.info(out)
    # expected: A 0->24 (last 4 overlapped) + B 2->30 minus its overlapped 4
    # = 24 + (28 - 4) = 48 s
    assert abs(info.frames / SR - 48.0) < 1.5
    assert len(cues["tracks"]) == 2
    assert cues["tracks"][1]["mix_start"] < cues["tracks"][0]["mix_end"]


def test_no_loudness_jump_at_seam(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 523.0)
    out = str(tmp_path / "mix.wav")
    cues = render_mix(two_track_plan(a, b), out_path=out, preview=False)
    y, _ = sf.read(out, dtype="float32")
    seam = int(cues["transitions"][0]["mix_time"] * SR)
    w = SR // 4
    rms_pre = np.sqrt(np.mean(y[seam - 2 * w: seam - w] ** 2))
    rms_post = np.sqrt(np.mean(y[seam + w: seam + 2 * w] ** 2))
    db = 20 * np.log10(rms_post / rms_pre)
    assert abs(db) < 1.5    # spec: no >1.5 dB jump at seams


def test_slam_cut_has_zero_overlap(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 660.0)
    out = str(tmp_path / "mix.wav")
    plan = two_track_plan(a, b, style="slam_cut", overlap=0.0)
    cues = render_mix(plan, out_path=out, preview=False)
    assert abs(sf.info(out).frames / SR - 52.0) < 1.5  # 24 + 28, no overlap


def test_preview_is_short(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_tone(a, 440.0)
    write_tone(b, 660.0)
    out = str(tmp_path / "preview.wav")
    render_mix(two_track_plan(a, b), out_path=out, preview=True)
    assert sf.info(out).frames / SR < 35.0   # ~30 s around 1 seam + gap
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_render.py -q`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement**

`aidj/render.py`:

```python
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from aidj.dsp import (echo_tail, equal_power_crossfade, loudness_normalize,
                      lowpass_sweep, split_bands, time_stretch)
from aidj.models import MixPlan, Transition

SR = 44100
PREVIEW_PAD = 15.0   # seconds either side of a seam
PREVIEW_GAP = 1.0


def _load(path: str) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    if sr != SR:
        y = soxr.resample(y, sr, SR).astype(np.float32)
    return loudness_normalize(y, SR)


def _blend(tail: np.ndarray, head: np.ndarray, style: str) -> np.ndarray:
    """Render the overlap region for one transition style."""
    n = min(len(tail), len(head))
    tail, head = tail[:n], head[:n]
    if style == "bass_swap":
        lo_a, hi_a = split_bands(tail, SR)
        lo_b, hi_b = split_bands(head, SR)
        # bass hard-swaps at the midpoint; tops crossfade smoothly
        mid = n // 2
        lo = np.concatenate([lo_a[:mid], lo_b[mid:]])
        return lo + equal_power_crossfade(hi_a, hi_b)
    if style == "filter_sweep":
        swept = lowpass_sweep(tail, SR, start_hz=18000.0, end_hz=180.0)
        return equal_power_crossfade(swept, head)
    if style == "ambient_fade":
        return equal_power_crossfade(tail, head)
    raise ValueError(f"style {style} does not use an overlap blend")


def render_mix(plan: MixPlan, out_path: str, preview: bool = False) -> dict:
    """Execute a MixPlan. Returns the cue dict (also written next to
    out_path as cues.json). Streams to disk chunk by chunk."""
    cues: dict = {"tracks": [], "transitions": []}
    seam_times: list[float] = []
    written = 0.0

    out = sf.SoundFile(out_path, "w", samplerate=SR, channels=2)

    def emit(chunk: np.ndarray) -> None:
        nonlocal written
        out.write(np.clip(chunk, -1.0, 1.0))
        written += len(chunk) / SR

    try:
        idx0 = plan.order[0]
        audio = _load(plan.tracks[idx0])
        pos = 0  # samples already consumed from current track
        cues["tracks"].append({"index": idx0, "path": plan.tracks[idx0],
                               "mix_start": 0.0})

        for t in plan.transitions:
            e = int(t.exit_time * SR)
            ov = int(t.overlap_seconds * SR)
            nxt = _load(plan.tracks[t.to_idx])
            b0 = int(t.entry_time * SR)

            if t.style == "slam_cut":
                emit(audio[pos:e])
                seam = written
                consumed = b0
            elif t.style == "echo_out":
                emit(audio[pos:e - ov])
                seam = written
                tail = echo_tail(audio[e - ov:e], SR,
                                 delay_seconds=0.25, feedback=0.5)
                head = nxt[b0:b0 + len(tail)]
                n = min(len(tail), len(head))
                emit(tail[:n] * 0.7 + head[:n])
                consumed = b0 + n
            else:
                emit(audio[pos:e - ov])
                seam = written
                head = nxt[b0:b0 + int(ov * t.stretch_ratio) + SR]
                head = time_stretch(head, SR, t.stretch_ratio)[:ov]
                emit(_blend(audio[e - ov:e], head, t.style))
                consumed = b0 + ov

            cues["tracks"][-1]["mix_end"] = written
            cues["transitions"].append({"from": t.from_idx, "to": t.to_idx,
                                        "style": t.style, "mix_time": seam})
            cues["tracks"].append({"index": t.to_idx,
                                   "path": plan.tracks[t.to_idx],
                                   "mix_start": seam})
            seam_times.append(seam)
            audio, pos = nxt, consumed

        emit(audio[pos:])
        cues["tracks"][-1]["mix_end"] = written
    finally:
        out.close()

    if preview:
        _cut_preview(out_path, seam_times)

    Path(out_path).with_suffix(".cues.json").write_text(json.dumps(cues, indent=2))
    return cues


def _cut_preview(mix_path: str, seam_times: list[float]) -> None:
    """Rewrite mix file as ±15 s windows around each seam, 1 s gaps."""
    y, _ = sf.read(mix_path, dtype="float32", always_2d=True)
    gap = np.zeros((int(PREVIEW_GAP * SR), 2), dtype=np.float32)
    parts = []
    for s in seam_times:
        a = max(0, int((s - PREVIEW_PAD) * SR))
        b = min(len(y), int((s + PREVIEW_PAD) * SR))
        parts += [y[a:b], gap]
    if parts:
        sf.write(mix_path, np.concatenate(parts[:-1]), SR)


def export_mp3(wav_path: str, mp3_path: str) -> None:
    import subprocess
    subprocess.run(["ffmpeg", "-y", "-i", wav_path,
                    "-codec:a", "libmp3lame", "-q:a", "2", mp3_path],
                   check=True, capture_output=True)
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_render.py -q`
Expected: `4 passed`

- [ ] **Step 5: Run the full suite**

Run: `pytest -q`
Expected: all tests pass

- [ ] **Step 6: Commit**

```powershell
git add aidj/render.py tests/test_render.py
git commit -m "feat: streaming mix renderer with style blends, cues, preview"
```

---

### Task 10: Acquire + publish (thin shells, mocked tests)

**Files:**
- Create: `aidj/acquire.py`
- Create: `aidj/publish.py`
- Test: `tests/test_acquire_publish.py`

- [ ] **Step 1: Write failing tests**

`tests/test_acquire_publish.py`:

```python
import json
from unittest.mock import MagicMock, patch
from aidj.acquire import acquire_playlist, list_local_dir
from aidj.publish import publish_order


def test_list_local_dir_finds_audio(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "b.wav").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    files = list_local_dir(str(tmp_path))
    assert [f.name for f in files] == ["a.mp3", "b.wav"]


def test_acquire_invokes_spotdl_and_lists_results(tmp_path):
    def fake_run(cmd, **kw):
        (tmp_path / "song.mp3").write_bytes(b"x")
        return MagicMock(returncode=0)
    with patch("aidj.acquire.subprocess.run", side_effect=fake_run) as m:
        files = acquire_playlist("https://open.spotify.com/playlist/xyz",
                                 out_dir=str(tmp_path))
    assert m.called and "spotdl" in m.call_args[0][0][0]
    assert [f.name for f in files] == ["song.mp3"]


def test_publish_creates_playlist_in_order():
    sp = MagicMock()
    sp.current_user.return_value = {"id": "user1"}
    sp.user_playlist_create.return_value = {"id": "pl1"}
    publish_order(sp, name="DJ Mix · Test · 2026-06-12",
                  track_ids=["t3", "t1", "t2"])
    sp.user_playlist_create.assert_called_once()
    sp.playlist_add_items.assert_called_once_with("pl1", ["t3", "t1", "t2"])
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_acquire_publish.py -q`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement**

`aidj/acquire.py`:

```python
from __future__ import annotations
import subprocess
from pathlib import Path

AUDIO_EXTS = {".mp3", ".m4a", ".ogg", ".opus", ".flac", ".wav"}


def list_local_dir(d: str) -> list[Path]:
    return sorted(p for p in Path(d).iterdir()
                  if p.suffix.lower() in AUDIO_EXTS)


def acquire_playlist(url: str, out_dir: str = "library") -> list[Path]:
    """Download a Spotify playlist's tracks via the spotdl CLI.
    Failed tracks are spotdl's problem (it skips); we mix what arrived."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["spotdl", "download", url, "--output",
           str(out / "{artist} - {title}.{output-ext}")]
    try:
        subprocess.run(cmd, check=False)
    except FileNotFoundError:
        raise SystemExit(
            "spotdl not found. Install with: pip install 'aidj[dl]' "
            "(or pass a local folder of audio files instead of a URL)")
    files = list_local_dir(out_dir)
    if not files:
        raise SystemExit("No tracks were downloaded — check the URL.")
    return files
```

`aidj/publish.py`:

```python
from __future__ import annotations


def publish_order(sp, name: str, track_ids: list[str]) -> str:
    """Create a playlist with tracks in the planner's order.
    `sp` is an authenticated spotipy.Spotify client."""
    user = sp.current_user()["id"]
    pl = sp.user_playlist_create(user, name, public=False,
                                 description="Mixed by aidj")
    sp.playlist_add_items(pl["id"], track_ids)
    return pl["id"]


def make_client():
    import spotipy
    from spotipy.oauth2 import SpotifyOAuth
    return spotipy.Spotify(auth_manager=SpotifyOAuth(
        scope="playlist-modify-private",
        cache_path=".spotipy-token-cache"))
```

(`make_client` needs `SPOTIPY_CLIENT_ID` / `SPOTIPY_CLIENT_SECRET` /
`SPOTIPY_REDIRECT_URI` env vars — document in README, Task 11.)

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_acquire_publish.py -q`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```powershell
git add aidj/acquire.py aidj/publish.py tests/test_acquire_publish.py
git commit -m "feat: spotdl acquire shell and spotipy publish shell"
```

---

### Task 11: CLI + end-to-end smoke + README/HANDOFF

**Files:**
- Create: `aidj/cli.py`
- Create: `README.md`
- Create: `HANDOFF.md`
- Test: `tests/test_e2e.py`

- [ ] **Step 1: Write failing e2e test**

`tests/test_e2e.py`:

```python
import numpy as np
import soundfile as sf
from aidj.cli import run_mix

SR = 44100


def tone(path, freq, seconds=30.0):
    t = np.arange(int(SR * seconds)) / SR
    x = (np.sin(2 * np.pi * freq * t) * 0.2).astype(np.float32)
    sf.write(path, np.stack([x, x], axis=1), SR)


def test_local_dir_end_to_end(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    for i, f in enumerate((440.0, 523.0, 660.0)):
        tone(str(lib / f"{i}.wav"), f)
    out = run_mix(source=str(lib), out_dir=str(tmp_path / "out"),
                  vibe=None, keep_order=True, preview=False,
                  publish=False, seed=1, use_allin1=False, mp3=False)
    info = sf.info(out)
    assert info.frames > 30 * SR          # mixed something substantial
    assert (tmp_path / "out" / "mix.cues.json").exists()
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_e2e.py -q`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement**

`aidj/cli.py`:

```python
from __future__ import annotations
import argparse
import shutil
from datetime import date
from pathlib import Path

from aidj.acquire import acquire_playlist, list_local_dir
from aidj.analyze import analyze_track
from aidj.plan import build_mix_plan
from aidj.render import export_mp3, render_mix


def run_mix(source: str, out_dir: str = "out", vibe: str | None = None,
            keep_order: bool = False, preview: bool = False,
            publish: bool = False, seed: int = 0,
            use_allin1: bool = True, mp3: bool = True) -> str:
    if Path(source).is_dir():
        files = list_local_dir(source)
    else:
        files = acquire_playlist(source)
    if len(files) < 2:
        raise SystemExit("Need at least 2 tracks to mix.")

    print(f"Analyzing {len(files)} tracks (cached after first run)...")
    analyses = [analyze_track(str(f), use_allin1=use_allin1) for f in files]

    plan = build_mix_plan(analyses, keep_order=keep_order, vibe=vibe,
                          seed=seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(__import__("json").dumps(
        plan.to_json(), indent=2))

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


def _spotify_ids_for(plan) -> list[str]:
    """Track ids come from acquire metadata when the source was a playlist.
    A1 keeps this minimal: spotdl embeds no ids for local mixes, so publish
    only works for playlist sources where metadata.json exists."""
    meta = Path("library/metadata.json")
    if not meta.exists():
        return []
    import json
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
    a = ap.parse_args()
    run_mix(a.source, out_dir=a.out, vibe=a.vibe, keep_order=a.keep_order,
            preview=a.preview, publish=a.publish, seed=a.seed,
            use_allin1=not a.no_allin1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run to verify pass, then run everything**

Run: `pytest tests/test_e2e.py -q` → Expected: `1 passed`
Run: `pytest -q` → Expected: all pass

- [ ] **Step 5: Write README.md and HANDOFF.md**

`README.md`:

```markdown
# aidj — your own AI DJ

Turns a Spotify playlist (or a folder of audio files) into one continuous
DJ-style mix: structure-aware transition points, varied transition styles
(bass swaps, filter sweeps, echo-outs, slam cuts, ambient fades).

## Install

    py -3.11 -m venv .venv && .\.venv\Scripts\Activate.ps1
    pip install -e .[dev]            # core
    pip install -e .[dl,spotify]     # + spotdl download / Spotify publish
    pip install -e .[ml]             # + allin1 structure model (heavy)

External tools (optional, recommended): `ffmpeg` (mp3 export),
Rubber Band CLI + `pip install pyrubberband` (best time-stretch).

## Use

    aidj mix <spotify-playlist-url>          # download, analyze, mix
    aidj mix D:\Music\myfolder --keep-order  # mix local files as-is
    aidj mix <url> --vibe party --preview    # audition transitions only
    aidj mix <url> --publish                 # push reordered playlist
                                             # (needs SPOTIPY_CLIENT_ID,
                                             #  SPOTIPY_CLIENT_SECRET,
                                             #  SPOTIPY_REDIRECT_URI)

Output: `out/mix.mp3` + `out/mix.cues.json` + `out/plan.json`.

Weak machine? `--no-allin1` skips the neural model (classical analysis,
no torch). Analysis is cached per track in `cache/analysis/`.
```

`HANDOFF.md`:

```markdown
# HANDOFF

Spec: docs/superpowers/specs/2026-06-12-ai-dj-design.md
Plan: docs/superpowers/plans/2026-06-12-ai-dj-phase-a1.md

Status: Phase A1 complete when all plan tasks are checked.
Next: A2 = Demucs stems + candidate-transition auto-scoring; B = live player.
Constraints: weak laptop — no training, allin1 can offload to Kaggle
(only analysis JSONs cross over; cache dir cache/analysis/).
```

- [ ] **Step 6: Commit**

```powershell
git add aidj/cli.py tests/test_e2e.py README.md HANDOFF.md
git commit -m "feat: aidj CLI, end-to-end smoke test, docs"
```

---

### Task 12: First real listen (manual checkpoint)

No code — the human evaluation loop from spec §6.

- [ ] **Step 1:** Pick 3–5 real songs you know well, put them in a folder.
- [ ] **Step 2:** Run `aidj mix <folder> --no-allin1 --preview --out out\listen1`
- [ ] **Step 3:** Listen. Note per-transition: did it exit at a sane point? did the blend sound clean? Record notes in `HANDOFF.md`.
- [ ] **Step 4:** Try `pip install -e .[ml]` (allin1). If NATTEN fights Windows, don't burn hours — the Kaggle offload path (analyze there, copy `cache/analysis/*.json` back) is the designed escape hatch.
- [ ] **Step 5:** Re-run with allin1 analysis and compare transition point quality. Commit notes.

---

## Self-review (done at planning time)

- **Spec coverage:** acquire ✓(T10) analyze+cache+fallback ✓(T8) compatibility/ordering ✓(T2,T5) phrase-snapped points ✓(T4) style table+no-repeat+vibe ✓(T3) ±8 % cap ✓(T2,T5) render styles+loudness ✓(T6,T7,T9) preview ✓(T9) cues.json ✓(T9) publish ✓(T10) CLI flags ✓(T11) mp3 export ✓(T9,T11) weak-laptop/Kaggle ✓(T8 `use_allin1` flag, T12). Spec's `metadata.json` from acquire is only minimally used (`_spotify_ids_for`); full Spotify-id mapping via the spotdl `--save-file` option is deferred to when `--publish` is first exercised for real — acceptable A1 cut, noted in T11 code comment.
- **Placeholder scan:** no TBDs; every code step has complete code.
- **Type consistency:** `TrackAnalysis`/`MixPlan`/`Transition` field names match across T1/T4/T5/T8/T9; `select_style(f, prev_style, vibe, rng)` signature consistent T3/T5; `render_mix(plan, out_path, preview)` consistent T9/T11.
