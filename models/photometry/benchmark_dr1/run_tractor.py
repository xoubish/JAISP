"""Tractor baseline (upstream VIS profile ladder + forced photometry) on the DR1 photometry benchmark.

Same protocol as self_supervised/detcat/tractor_run.py, whose helpers are reused: SEP blobs on VIS, the chi-squared
profile ladder with every position frozen at the supplied centroid, then flux-only forced photometry in every band
with the VIS profiles held fixed. Differences here: the whole tile source list of scenes.py (deep detections + the
injected objects) is fitted, the PSF is the empirical per-tile kernel of scenes.py, and the six Rubin bands are
forced-photometered as well (the Q1 runner measured Euclid bands only). Sky is fixed at zero (background-subtracted
images), as upstream. Sources outside every SEP blob fall back to a point source, as in the Q1 runner.

Run from the repository root in the isolated Tractor environment, single-threaded BLAS:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 models/photometry/self_supervised/runs/tractor_env/bin/python \
        -m models.photometry.benchmark_dr1.run_tractor --tiles 0 100 --workers 40
Writes <bench>/work_tractor/<depth>/<tile>.csv (all sources of the tile, resumable); collect.py scores them.
"""
from __future__ import annotations

import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from ..self_supervised.detcat.tractor_run import (UJY_PER_NMGY, AstropyWCSAdapter, ConstantFitsWcs, ConstantSky, FrozenPositionSelector,
                                                  Image, LinearPhotoCal, NanoMaggies, PointSource, RaDecPos, Tractor, _clone_for_band,
                                                  run_model_selection, seed_fluxes, shape_parameters, tractor_image)
from .data import BENCH, MER_BANDS, RUBIN_BANDS, Benchmark
from .scenes import PsfLibrary, tile_inputs
from tractor.psf import PixelizedPSF  # noqa: E402

STATE = {}


def _init():
    STATE.update(B=Benchmark(), lib=PsfLibrary())


def rubin_image(inputs, k):
    """Tractor image of Rubin band k in its stored units (photocal scale 1), constant pixel PSF, zero sky."""
    mask = inputs["rubin__mask"][k]
    image, var = inputs["rubin__image"][k].astype(float), inputs["rubin__variance"][k].astype(float)
    twcs = ConstantFitsWcs(AstropyWCSAdapter(WCS(fits.Header.fromstring(inputs["rubin__wcs"]))))
    tim = Image(data=np.where(mask, image, 0.), invvar=np.where(mask, 1 / np.where(mask, var, 1.), 0.),
                psf=PixelizedPSF(inputs["rubin__psf_stamps"][k].astype(np.float32)), wcs=twcs,
                photocal=LinearPhotoCal(1., band=RUBIN_BANDS[k]), sky=ConstantSky(0.), name="rubin_" + RUBIN_BANDS[k])
    tim.freezeAllParams()
    return tim, 1.0


def forced(tim, scale, sources, band):
    """Flux-only forced photometry of all sources in one image; (flux, error, fitted) in image units."""
    clones = [_clone_for_band(s, band) for s in sources]
    for s in clones:
        s.freezeAllBut("brightness")
    invvar, fitted = tim.getInvvar(), []
    for s in clones:                                   # a source with no valid pixel has no derivative (see detcat/tractor_run)
        patch = s.getModelPatch(tim)
        if patch is None or patch.patch is None or not patch.patch.size:
            fitted.append(False)
            continue
        fitted.append(bool(np.any(invvar[patch.getSlice(tim)] > 0)))
    fitted = np.array(fitted)
    flux, error = np.full(len(clones), np.nan), np.full(len(clones), np.nan)
    active = [s for s, ok in zip(clones, fitted) if ok]
    if active:
        fit = Tractor([tim], active).optimize_forced_photometry(minsb=0., mindlnp=1., sky=False, variance=True)
        flux[fitted] = np.array([s.brightness.getFlux(band) for s in active]) * scale
        iv = np.asarray(fit.IV, float)
        error[fitted] = np.where(iv > 0, scale / np.sqrt(np.maximum(iv, 1e-300)), np.nan)
    return flux, error, fitted


def do_tile(task):
    tile, depth, out_path = task
    t0 = time.monotonic()
    try:
        inputs = tile_inputs(STATE["B"], tile, depth, STATE["lib"])
        sky, seeds = inputs["sky"], seed_fluxes(inputs)
        cat = Table(dict(ra=sky[:, 0], dec=sky[:, 1], flux_vis_sersic=seeds))
        tim, _ = tractor_image(inputs, "VIS")
        selected, counts = run_model_selection(cat, tim, tim.getImage(), tim.getInvvar(), pixscale_arcsec=.1,
                                               selector=FrozenPositionSelector(), n_workers=1)
        blobbed = np.array([s is not None for s in selected])
        sources = [s if s is not None else PointSource(RaDecPos(float(ra), float(dec)), NanoMaggies(VIS=float(seed) / UJY_PER_NMGY))
                   for s, (ra, dec), seed in zip(selected, sky, seeds)]
        for s in sources:
            s.freezeParam("pos")
        moved = max(np.hypot((s.getPosition().ra - ra) * np.cos(np.deg2rad(dec)), s.getPosition().dec - dec) * 3600 for s, (ra, dec) in zip(sources, sky))
        if moved > 1e-3:
            raise RuntimeError(f"positions moved by up to {moved:.4f} arcsec despite freezing")
        t_sel = time.monotonic() - t0
        shapes = [shape_parameters(s) for s in sources]
        rows = []
        jobs = [(b, lambda b=b: tractor_image(inputs, b)) for b in MER_BANDS] + [(b, lambda k=k: rubin_image(inputs, k)) for k, b in enumerate(RUBIN_BANDS)]
        for band, make in jobs:
            tim, scale = make()
            flux, error, fitted = forced(tim, scale, sources, band)
            for i, s in enumerate(sources):
                rows.append(dict(tile=tile, depth=depth, is_inj=bool(inputs["is_inj"][i]), id=int(inputs["source"][i]), band=band, flux=flux[i],
                                 flux_err=error[i], profile=type(s).__name__, blobbed=bool(blobbed[i]), fitted=bool(fitted[i]), **shapes[i]))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(str(out_path) + ".tmp", index=False)
        Path(str(out_path) + ".tmp").rename(out_path)
        return dict(tile=tile, depth=depth, n=len(sources), counts=counts, selection_seconds=t_sel, seconds=time.monotonic() - t0)
    except Exception:
        return dict(tile=tile, depth=depth, error=traceback.format_exc(), seconds=time.monotonic() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", type=int, nargs=2, default=[0, 3], help="range [a, b) in the order of Benchmark().tiles")
    ap.add_argument("--depths", nargs="+", default=["wide", "deep"])
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--out", default=str(BENCH / "work_tractor"))
    a = ap.parse_args()
    tiles = Benchmark().tiles[a.tiles[0]:a.tiles[1]]
    tasks = [(t, d, Path(a.out) / d / f"{t}.csv") for d in a.depths for t in tiles if not (Path(a.out) / d / f"{t}.csv").exists()]
    print(f"{len(tasks)} tile-depth tasks", flush=True)
    t0, status = time.time(), []
    with ProcessPoolExecutor(max_workers=min(a.workers, max(len(tasks), 1)), initializer=_init) as pool:
        futures = [pool.submit(do_tile, t) for t in tasks]
        for k, f in enumerate(as_completed(futures)):
            r = f.result()
            status.append(r)
            print(f"[{k + 1}/{len(tasks)}] {r['tile']} {r['depth']}: " + (f"FAILED\n{r['error'][-800:]}" if "error" in r else
                  f"{r['n']} sources, {r['counts']}, selection {r['selection_seconds']:.0f}s, total {r['seconds']:.0f}s") + f" ({time.time() - t0:.0f}s elapsed)", flush=True)
    if status:
        log = Path(a.out) / "status.jsonl"
        with open(log, "a") as fh:
            for r in status:
                fh.write(pd.Series(r).to_json() + "\n")


if __name__ == "__main__":
    main()
