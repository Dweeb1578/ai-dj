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
STEM_STRETCH_CAP = 1.25  # stem styles (vocal-dominant): mashup-grade stretch


def key_to_camelot(key: str) -> str:
    try:
        pitch, mode = key.split()
        pitch = _ALIAS.get(pitch, pitch)
        return _CAMELOT[(pitch, mode.lower())]
    except (KeyError, ValueError):
        raise ValueError(f"Unrecognised key: {key!r}") from None


def camelot_distance(a: str, b: str) -> int:
    na, la = int(a[:-1]), a[-1]
    nb, lb = int(b[:-1]), b[-1]
    ring = min((na - nb) % 12, (nb - na) % 12)
    return ring + (0 if la == lb else 1)


def bpm_ratio(a: float, b: float) -> float:
    """Best tempo ratio (>=1) allowing half/double-time equivalence."""
    if a <= 0 or b <= 0:
        return math.inf
    best = min(abs(math.log(a * m / b)) for m in (0.5, 1.0, 2.0))
    return math.exp(best)


def bpm_compatible(a: float, b: float, cap: float = STRETCH_CAP) -> bool:
    return bpm_ratio(a, b) <= cap


def stretch_ratio(outgoing_bpm: float, incoming_bpm: float) -> float:
    """Time-stretch ratio for the incoming head so its beats land on the
    outgoing grid. >1 = speed up, <1 = slow down. Uses the half/double
    multiple closest to the outgoing tempo."""
    if outgoing_bpm <= 0 or incoming_bpm <= 0:
        return 1.0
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
