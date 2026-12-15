# AI DJ

[Listen to a 30-second transition](https://vrishabnair.vercel.app/audio/ai-dj-transition.mp3). At 0:15 the second track comes in. For about 3.46 seconds you can hear both tracks as the filter sweep moves from Sundown to Carriage.

Turns a Spotify playlist (or a folder of audio files) into one continuous
DJ-style mix: structure-aware transition points, varied transition styles
(bass swaps, filter sweeps, echo-outs, slam cuts, ambient fades).

## Reproduce the transition

After installing the CLI and ffmpeg, [download the demo inputs](https://github.com/Dweeb1578/ai-dj/raw/main/examples/transition.zip) and extract the archive. From the extracted directory, run

```sh
aidj mix demo-inputs --no-allin1 --keep-order --seed 9 --candidates 1 --preview --out sweep
```

Both inputs are original synthetic instrumentals at 120 BPM. The archive includes the mix plan and listening preview. Times in the plan refer to the full tracks. The preview adds short fades at the outer edges.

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
