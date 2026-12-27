# Repository Structure Contract

This repository follows the workspace `repository-structure` contract (`code/<stage>/` -> `output/<stage>/`) with a documented root-level LaTeX entry exception for Overleaf and VS Code LaTeX Workshop compatibility.

## Stage Mapping

| Stage / Area | Source Owner | Generated Outputs | Notes |
| :--- | :--- | :--- | :--- |
| Figure & Number Generation | `code/figures/` (`style.py`, `build_all_figures.py`) | `output/figures/` (`fig1..fig5.{pdf,png}`, `paper_numbers.json`) | Reads frozen JSON results from `../RFIC_Amplifier/output/stacked_pixel_engine/` |
| IEEEtran Manuscript | `main.tex`, `sections/*.tex`, `refs.bib`, `latexmkrc` | `output/manuscript/Multilayer_Pixel_RFIC_Draft.pdf`, `output/manuscript/build/` | Root-level `main.tex` and `sections/` preserved as standard Overleaf / `latexmk` convention |
| Local Scratch & Visual QA | — | `.local/tmp/pdf_pages/` | Git-ignored page renders for visual QA |

## Entry Points
- Rebuild figures & verified numbers: `code/figures/build_all_figures.py`
- Compile manuscript PDF: `latexmk` (configured via `latexmkrc` to write intermediate build files into `output/manuscript/build/`)
- Root Python package guard: `code/__init__.py` is intentionally omitted to avoid shadowing Python's standard-library `code` module.
