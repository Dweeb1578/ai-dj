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
        raise RuntimeError(
            "spotdl not found. Install with: pip install 'aidj[dl]' "
            "(or pass a local folder of audio files instead of a URL)")
    files = list_local_dir(out_dir)
    if not files:
        raise RuntimeError("No tracks were downloaded — check the URL.")
    return files
