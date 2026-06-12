# Kaggle analysis offload

allin1 (the neural structure model) won't build on Windows/Python 3.14
(madmom + NATTEN need a C toolchain). This notebook runs it on Kaggle GPU
and produces the exact JSONs `aidj`'s analyzer caches locally.

## Manual path (no CLI needed)

1. Go to kaggle.com → Create → New Notebook → File → Import Notebook →
   upload `allin1-analyze.ipynb`.
2. Add Input → Upload Dataset → select the audio files from `library\`
   (the downloaded songs). Name it anything.
3. Settings: Accelerator = GPU T4. Run All (~1-2 min per track).
4. Download `/kaggle/working/cache_analysis/` (Output tab) and copy the
   `*.json` files into `cache\analysis\` in this repo.
5. Re-run the mix — any aidj command. The cache is keyed by file hash, so
   the neural analyses are picked up automatically; `--no-allin1` no
   longer matters for cached tracks.

## CLI path (automated)

Requires `pip install kaggle` in the venv (credentials already at
`~/.kaggle/kaggle.json`):

    kaggle datasets create -p <folder with audio + dataset-metadata.json>
    kaggle kernels push -p kaggle\          (needs kernel-metadata.json)
    kaggle kernels output <user>/<kernel> -p cache\analysis\
