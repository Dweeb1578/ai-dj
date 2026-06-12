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
    exit_time: float       # seconds in outgoing track where A's full-volume playback ends
    entry_time: float      # seconds in incoming track where playback starts
                            # (inside B's intro for blend styles; B's body start
                            # for cut styles)
    length_bars: int
    overlap_seconds: float # blend region after exit_time (blend styles) /
                            # echo region before exit (echo_out) / 0 (slam_cut)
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
