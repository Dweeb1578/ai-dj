from __future__ import annotations
from pathlib import Path

import numpy as np

_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from demucs.pretrained import get_model
        _MODEL = get_model("htdemucs")
        _MODEL.eval()
    return _MODEL


def split_vocals(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Split a stereo float32 (n, 2) array into (vocals, instrumental).

    instrumental = x - vocals (same shape as x, possibly trimmed to the
    shortest common length after resampling). Raises on any failure; the
    caller is expected to fall back to a crossfade.
    """
    import torch
    from demucs.apply import apply_model

    model = _get_model()
    wav = torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32))
    if sr != model.samplerate:
        import torchaudio
        wav = torchaudio.functional.resample(wav, sr, model.samplerate)
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        sources = apply_model(model, wav[None], device="cpu", progress=False)[0]
    sources = sources * (ref.std() + 1e-8) + ref.mean()
    vocals = sources[model.sources.index("vocals")]
    if model.samplerate != sr:
        import torchaudio
        vocals = torchaudio.functional.resample(vocals, model.samplerate, sr)
    vocals = vocals.cpu().numpy().T.astype(np.float32)
    n = min(len(x), len(vocals))
    return vocals[:n], (x[:n] - vocals[:n])


def split_vocals_cached(x: np.ndarray, sr: int,
                        cache_key: str | None = None,
                        cache_dir: str = "cache/stems",
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Like split_vocals, but caches the vocals array on disk.

    cache_key=None disables caching. The instrumental is always derived as
    x - vocals (not cached), so x must be the same length/content across
    calls for a given cache_key.
    """
    if cache_key is None:
        return split_vocals(x, sr)

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache / f"{cache_key}.npz"
    if entry.exists():
        vocals = np.load(entry)["vocals"]
    else:
        vocals, _ = split_vocals(x, sr)
        np.savez(entry, vocals=vocals)
    n = min(len(x), len(vocals))
    return vocals[:n], (x[:n] - vocals[:n])
