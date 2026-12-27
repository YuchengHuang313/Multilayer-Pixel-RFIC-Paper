# Multilayer-Pixel-RFIC-Paper

IEEEtran journal manuscript draft building upon `PiCS` (`../Pixel-Surrogate-Paper`) and extending pixel-circuit electromagnetic surrogates to generalized all-10-layer TSMC 65nm RFIC passives (`v28` `79ch` & `v29` `341ch` 1:1), differentiable Gate/Drain/Source (`G/D/S`) transistor layout optimization, and active+passive library-driven automated LNA assembly.

## Four-Part Framework
- **Part A (`138P` Pure-Physics Circuit)**: All-10-layer (`M10..M1` + `9` vias + 3-D Silicon substrate) center-node rPEEC circuit with exact 2-D finite-width rectangular cross-section Maxwell initialization and passive series Foster `RL` proximity dispersion.
- **Part B (`v29`, `341ch` 1:1 D4-Equivariant CNN)**: Port-aware norm-free multi-scale `2-D D4-UNet64` applying multiplicative 1:1 per-branch, per-lumped-element local corrections (`step 0 == exact Part A`), compared head-to-head against node-tied `79ch` (`v28`).
- **Part C (`G/D/S` Transistor Layout Optimization)**: Direct gradient backpropagation from a Spectre-characterized `3x3` RF transistor `(Y_MOS, C_Y)` into pixelated Gate, Drain, and Source networks via safeguarded Augmented Lagrangian (`ALM`) + Helmholtz filtering + `1`-bit `STE`.
- **Part D (Library-Driven LNA Synthesis)**: Structured framework placeholder connecting Physical Active Device Libraries and Passive/Matching-Network Libraries through multi-stage Dynamic Programming (`DP`) synthesis.

## Quick Build

### 1. Regenerate Vector Figures & Verified Numbers
```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /volumes/research-localdata/yhuang546/miniconda3/envs/quant-agent/bin/python code/figures/build_all_figures.py
```

### 2. Compile IEEEtran PDF (`latexmk`)
```bash
export PATH=/volumes/research-localdata/mcao53/texlive/bin-wrap:/volumes/research-localdata/mcao53/texlive/2026/bin/x86_64-linux:/usr/bin:$PATH
latexmk
cp output/manuscript/build/main.pdf output/manuscript/Multilayer_Pixel_RFIC_Draft.pdf
```
