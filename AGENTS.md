# Multilayer-Pixel-RFIC-Paper Workspace Rules

## Placement & Build Hygiene
- Keep all repository files and caches under `/volumes/research-localdata/yhuang546/Multilayer-Pixel-RFIC-Paper/`. Put temporary page renders and scratch files inside `.local/tmp/`. Never write files under `/tmp`, `/home`, or `/`.
- Do not modify files in sibling repositories (`../Pixel-Surrogate-Paper`, `../RFIC_Amplifier`) from this manuscript repository; treat their artifacts as read-only inputs.
- Keep Python implementation under `code/figures/` (do not add `code/__init__.py`) and generated figure artifacts under `output/figures/`.

## TeX Live & Figure Reproducibility
- Compile with user-installed TeX Live 2026:
  ```bash
  export PATH=/volumes/research-localdata/mcao53/texlive/bin-wrap:/volumes/research-localdata/mcao53/texlive/2026/bin/x86_64-linux:/usr/bin:$PATH
  latexmk
  ```
- Regenerate all figures and verified numerical tables via:
  ```bash
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    /volumes/research-localdata/yhuang546/miniconda3/envs/quant-agent/bin/python code/figures/build_all_figures.py
  ```

## Writing & Terminology Rules
- Keep one sentence per line in every `.tex` file under `sections/` for clean Git diffs.
- Every numerical claim in prose, tables, and figures must trace directly to `output/figures/paper_numbers.json` extracted from frozen benchmark artifacts.
- Never use internal regime codes (`R1..R5`) in prose, tables, or figure labels; use human-readable vertical stack names (`Single Signal`, `Top Dual M10+M9`, `Mid/Low M9-M1`, `Skip-Layer`, `Full 7-10L`).
- Keep descriptions physically plain and descriptive; avoid unrequested mathematical jargon or non-standard naming.
