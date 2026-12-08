# NISP grism experiments (obs 3025, EDF-F) — parked Dec 2026

Goal: test whether the frozen 10-band foundation model adds value on Euclid slitless spectra.
Outcome so far: no gain shown. Parked until the foundation is retrained on DR1.

| Script | What it does | Result |
|---|---|---|
| `validate_geometry.py`, `overlay_traces.py` | check our SIR geometry against location tables and frames | traces match to <0.1 px |
| `scene_test.py`, `run_detector.py` | per-source forward model (VIS shape x free spectrum), held-out dither test | held-out median abs chi 2.05 |
| `cube_pilot.py`, `cube_diag.py`, `run_cube_gpu.sh` | pixel cube from foundation features, dispersed through the geometry | 2.08: ties the per-source model |
| `compare_sir_cube.py` | 1D spectra: SIR vs per-source vs cube | shapes agree to ~20% |
| `decontam_extract.py` | subtract cube contaminants, compare dither-to-dither consistency | worse than SIR |
| `line_finder.py`, `line_eval.py` | matched-filter line search along traces, detect/confirm between dithers | 26 lines in 24 galaxies on det23 (~2 false) when all 4 dithers agree; VIS shape ~ point-source template |
| `fig_decontam_example.py` | reader figure for the per-source model | |

Not run: line identification with foundation features (only 47 spec-z sources with four dithers locally).
To resume: a field with several visits, a few hundred spec-z among line emitters, all detectors inside the foundation footprint.

Library code: `models/grism/`. Data: `data/sir_edff/` (not tracked). Kernel: `nisps_kernel_fit_kfit2.npz`.
Run outputs (`*.pt`, `*.npz`, logs) are not tracked. Literature review: `reports/Grism science with foundation models.md`.
