# DR1 photometry benchmark

Truth-based test set for photometry heads on the 322 held-out EDF-S tiles (`logs/val_tiles_seed42.txt`).
Data: `/stage/irsa-jointproc-data00/JAISP/photometry_benchmark_dr1` (override with `JAISP_PHOT_BENCH`).

## What it contains

| file | content |
|---|---|
| `donors.csv`, `donors_{rubin,mer,nat}.npy` | 2002 real sources cut from the deep tiles in all bands and grids (57% galaxy-like) |
| `injections.csv` | 9323 injected objects: position, donor, scale, kind, separation, exact total flux per band (`true_<band>`) |
| `sources.csv` | the 202k deep detections of the tiles, with neighbour distance and distance to the nearest injection |
| `results/` | method outputs and score tables |

Injected objects are real galaxies and stars scaled fainter (scale <= 0.2) and pasted on a 0.6" lattice, which keeps
Rubin (0.2"), MER (0.1") and native NISP (0.3") registered without resampling. The injected object is the stamp
itself, so the truth is exact. Kinds: `iso` (2561), `pair` (4508, two injected objects 0.6"-3" apart), `near_real`
(2254, next to a real source). Peak significance in the wide VIS image runs from 5 to 150.

Three tests:
1. injections: recovered / true flux per band, by S/N and by separation; colour errors.
2. real sources: the same method on wide-depth and on deep inputs (deep is ~1 mag deeper in every Euclid band).
3. shapes: render the model of bright real galaxies and compare with the deep image (no scorer yet).

## Use

```python
from photometry.benchmark_dr1.data import Benchmark
from photometry.benchmark_dr1 import score
B = Benchmark()
d = B.load(tile, "wide")            # Rubin, MER and native arrays with the injections added; "deep" for the deep tiles
rows = B.injections(tile)           # x, y are MER pixels; data.mer_to_rubin / rubin_to_native convert
# hand in: inj_id, band, flux [, flux_err]  with band in u g r i z y VIS Y J H Yn Jn Hn, flux in image units
by_snr, by_sep = score.score_injections(B.inj, flux_table)
colours = score.score_colours(B.inj, flux_table)
real = score.score_real(B.src, real_table)       # src_id, band, flux_wide, flux_deep
```

Rebuild: `python -m photometry.benchmark_dr1.build` (from `models/`, ~2 min with 32 workers; `--tiles` takes any
tile list, e.g. training tiles for a training-time injection set). Baseline: `python -m photometry.benchmark_dr1.baseline_aperture`.

## Model-fitting baselines (Q1 mixture photometer, Tractor)

`scenes.py` is the shared adapter: per tile it builds the source list (injections + de-duplicated deep detections),
masks, positions and one empirical PSF kernel per band and depth (stars of the tiles themselves; see its docstring),
in the input layout of `self_supervised/detcat`. `run_mixture.py` runs the Q1 mixture photometer (one 12" scene per
target, neighbours within 10" fitted jointly, fixed robust background, prior modes `image` / `population` /
`foundation`), `run_tractor.py` the upstream Tractor VIS profile ladder with frozen positions and forced photometry in
all ten bands. `collect.py` writes `results/<method>_{inj,real}.csv` and the score tables.

```bash
# from models/ : PSF library (once)
python -m photometry.benchmark_dr1.scenes --workers 32
# from the repository root, single-threaded BLAS; tiles are a range in the order of Benchmark().tiles
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m models.photometry.benchmark_dr1.run_mixture --tiles 0 100 --workers 40
models/photometry/self_supervised/runs/tractor_env/bin/python -m models.photometry.benchmark_dr1.run_tractor --tiles 0 100 --workers 40
# from models/
python -m photometry.benchmark_dr1.collect --method mixture --work work_mixture --mode image --tiles 0 100
python -m photometry.benchmark_dr1.collect --method tractor --work work_tractor --tiles 0 100
```

Cost: mixture ~3 s per target and core (two prior modes); Tractor 5-10 min per tile and depth on one core.

## Caveats

- Donors come from the deep stacks, so their PSF is the deep-stack PSF; a single wide visit differs slightly.
- The deep field is crowded (median neighbour distance 1.9"). Donors only need no detection within 2.5" and
  nothing above 5% of their VIS peak within 3.8"; fainter neighbours are masked out of the stamp. Objects larger
  than ~2.5" in radius are excluded, so the largest galaxies are tested on real data only.
- Injected objects add no photon noise of their own and the variance maps are unchanged.
- Rubin has one depth, so test 2 is Euclid-only; Rubin fluxes are tested by injections.
