"""Q1 mixture photometer (self_supervised/mixture.py, calibrated priors) on the DR1 photometry benchmark.

Every target is the central source of its own 12" ten-band scene (detcat.prepare.scene_for_source), with all
sources of the tile list within `--neighbour` arcsec fitted jointly; only the central measurement is kept. Prior
modes that need no foundation model: `image` (VIS-image prior, primary) and `population`; `foundation` uses the Q1
(paper-1) encoder and is only a labelled extra. The final signed flux uses the fixed robust background
(`fit_multiband(..., fixed_background=True)`); no source is flagged as a point source. PSFs are the empirical
per-tile kernels of scenes.py in all ten bands.

Run from the repository root (the prior checkpoint pickles `models.photometry...` classes):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m models.photometry.benchmark_dr1.run_mixture \
        --tiles 0 100 --workers 40
Writes <bench>/work_mixture/<depth>/<tile>.csv (resumable); collect.py turns them into results/ and scores.
`--inj-only` / `--real-only` with different `--out` folders split the two tests (e.g. to add the foundation mode to
the injections only); collect.py accepts several work folders.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..self_supervised.detcat.prepare import scene_for_source
from ..self_supervised import mixture as _mixture
from ..self_supervised.mixture import SCALES, fit_multiband
from ..self_supervised.run_mixture import predict_prior
from ..self_supervised.scene_features import image_features
from .data import BENCH, Benchmark
from .scenes import PsfLibrary, targets, tile_inputs

ROOT = Path(__file__).resolve().parents[3]
PRIORS = ROOT / "models/photometry/self_supervised/runs/q1_mixture_calibrated/priors.pt"
STATE = {}


def _init(modes, neighbour, max_sources):
    torch.set_num_threads(1)
    cp = torch.load(PRIORS, map_location="cpu", weights_only=False)
    if not np.array_equal(cp["metadata"]["scales_arcsec"], SCALES):
        raise ValueError("Checkpoint and renderer size dictionaries differ")
    STATE.update(cp=cp, B=Benchmark(), lib=PsfLibrary(), modes=modes, neighbour=neighbour, max_sources=max_sources)
    if "foundation" in modes:
        from ..self_supervised.scene_features import SceneEncoder
        STATE["encoder"] = SceneEncoder(ROOT / cp["metadata"]["original"]["foundation_checkpoint"])


def fit_target(inputs, i):
    """{mode: per-band fits} for source i of the tile list, or a failure string."""
    scene, info = scene_for_source(inputs, i, inputs["psf_sigma"], neighbor_arcsec=STATE["neighbour"], max_sources=STATE["max_sources"])
    if scene is None:
        return info, None
    n = len(scene["sky"])
    for k, b in enumerate("ugrizy"):                               # pixel kernels in Rubin too (detcat used Gaussians there)
        scene["bands"]["rubin_" + b]["psf_kernels"] = np.repeat(inputs["rubin__psf_stamps"][k][None], n, axis=0)
    cp, meta = STATE["cp"], STATE["cp"]["metadata"]
    item = dict(scene=scene, image=image_features(scene))
    if "foundation" in STATE["modes"]:
        item["foundation"] = STATE["encoder"](scene)
    banks, out = {}, {}
    for mode in STATE["modes"]:
        if mode == "population":
            prior, precision = np.tile(cp["population"], (n, 1)), cp.get("population_precision")
        else:
            prior, precision = predict_prior(item, cp["heads"][mode], cp["population"], mode), cp["heads"][mode].get("precision")
        out[mode] = fit_bands(scene, prior, banks=banks, prior_precision=precision, strength=meta["prior_strength"],
                              band_strength=meta["band_strength"], fixed_background=True)
    return out, info


def fit_bands(scene, prior, **kw):
    """fit_multiband; if it fails and a non-VIS band is less than half valid (e.g. Rubin NO_DATA), refit without such
    bands instead of losing all ten. The photometer loops over its module-level BANDS, which is narrowed for the call."""
    try:
        return fit_multiband(scene, prior, **kw)
    except ValueError:
        dead = [b for b, d in scene["bands"].items() if b != "euclid_VIS" and float(d["mask"].float().mean()) < 0.5]
        if not dead:
            raise
        all_bands = _mixture.BANDS
        _mixture.BANDS = tuple(b for b in all_bands if b not in dead)
        try:
            return fit_multiband(scene, prior, **kw)
        finally:
            _mixture.BANDS = all_bands


def do_tile(task):
    tile, depth, out_path, limit, stride, inj_only, real_only = task
    t0 = time.time()
    B = STATE["B"]
    inputs = tile_inputs(B, tile, depth, STATE["lib"])
    idx_inj, idx_real = targets(B, inputs, real_stride=stride)
    todo = list(idx_inj) if depth == "wide" and not real_only else []    # injections are scored on the wide tiles only
    if not inj_only:
        todo += list(idx_real)
    if limit:
        todo = todo[:limit]
    rows = []
    for i in todo:
        base = dict(tile=tile, depth=depth, is_inj=bool(inputs["is_inj"][i]), id=int(inputs["source"][i]))
        try:
            fits, info = fit_target(inputs, int(i))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            fits, info = f"{type(exc).__name__}: {exc}", None
        if info is None:
            rows.append(dict(base, mode="", band="", failure=str(fits)))
            continue
        for mode, res in fits.items():
            for band, r in res.items():
                rows.append(dict(base, mode=mode, band=band.split("_")[1], flux=r["flux"][0], flux_err=r["error"][0], footprint=r["footprint"][0],
                                 reduced_chi2=r["reduced_chi2"], condition=r["condition"], background=r["background"], n_scene=info["n_sources"],
                                 truncated=info["truncated"], eff_scale=float(r["weights"][0] @ SCALES), failure=""))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(str(out_path) + ".tmp", index=False)
    Path(str(out_path) + ".tmp").rename(out_path)
    return tile, depth, len(todo), time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", type=int, nargs=2, default=[0, 3], help="range [a, b) in the order of Benchmark().tiles")
    ap.add_argument("--depths", nargs="+", default=["wide", "deep"])
    ap.add_argument("--modes", nargs="+", default=["image", "population"])
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--neighbour", type=float, default=10.0, help="radius (arcsec) of the jointly fitted neighbours")
    ap.add_argument("--max-sources", type=int, default=60)
    ap.add_argument("--real-stride", type=int, default=1, help="keep every n-th eligible real source (src_id %% n == 0)")
    ap.add_argument("--inj-only", action="store_true")
    ap.add_argument("--real-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="targets per tile, for smoke tests")
    ap.add_argument("--out", default=str(BENCH / "work_mixture"))
    a = ap.parse_args()
    tiles = Benchmark().tiles[a.tiles[0]:a.tiles[1]]
    tasks = []
    for depth in a.depths:
        if a.inj_only and depth != "wide":
            continue
        for t in tiles:
            p = Path(a.out) / depth / f"{t}.csv"
            if not p.exists():
                tasks.append((t, depth, p, a.limit, a.real_stride, a.inj_only, a.real_only))
    print(f"{len(tasks)} tile-depth tasks, modes {a.modes}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(a.workers, max(len(tasks), 1)), initializer=_init, initargs=(a.modes, a.neighbour, a.max_sources)) as pool:
        futures = [pool.submit(do_tile, t) for t in tasks]
        for k, f in enumerate(as_completed(futures)):
            tile, depth, n, sec = f.result()
            print(f"[{k + 1}/{len(tasks)}] {tile} {depth}: {n} targets in {sec:.0f}s ({time.time() - t0:.0f}s elapsed)", flush=True)


if __name__ == "__main__":
    main()
