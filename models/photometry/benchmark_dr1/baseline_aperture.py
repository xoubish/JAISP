"""Naive baseline for the DR1 photometry benchmark: circular apertures at the known positions.

No deblending, no aperture correction: the small aperture shows the noise floor, the large one the total flux a
blind aperture gets. Sky = median in a 4"-5" annulus. Written in the format score.py expects.

usage: python -m photometry.benchmark_dr1.baseline_aperture [--radius 1.0 2.5] [--workers 24]
       -> <bench>/results/aperture_r<radius>_{inj,real}.csv
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .data import BENCH, MER_BANDS, NAT_BANDS, RUBIN_BANDS, Benchmark, mer_to_rubin, rubin_to_native

_B = None
RADII = (1.0, 2.5)


def aperture(img, var, x, y, scale, radius, half=30):
    """Sky-subtracted aperture sum and its error at pixel (x, y); linear weights on the aperture edge."""
    x0, y0 = int(round(x)), int(round(y))
    h = int(np.ceil(5.2 / scale)) + 1
    ys = slice(max(y0 - h, 0), min(y0 + h + 1, img.shape[0]))
    xs = slice(max(x0 - h, 0), min(x0 + h + 1, img.shape[1]))
    if ys.stop <= ys.start or xs.stop <= xs.start:
        return np.nan, np.nan
    c, v = img[ys, xs].astype(np.float64), var[ys, xs].astype(np.float64)
    yy, xx = np.mgrid[ys, xs]
    rho = np.hypot(xx - x, yy - y) * scale
    w = np.clip((radius - rho) / scale + 0.5, 0, 1)
    ann = (rho > 4.0) & (rho < 5.0) & np.isfinite(c)
    sky = np.median(c[ann]) if ann.sum() > 10 else 0.0
    ok = np.isfinite(c)
    if (w[~ok] > 0).any():
        return np.nan, np.nan
    return float((w * (np.nan_to_num(c) - sky)).sum()), float(np.sqrt((w * w * np.nan_to_num(v)).sum()))


def measure(d, x_mer, y_mer, radius):
    """{band key: (flux, err)} for one position given in MER pixels."""
    rx, ry = mer_to_rubin(x_mer), mer_to_rubin(y_mer)
    nx, ny = rubin_to_native(rx), rubin_to_native(ry)
    out = {}
    for k, b in enumerate(RUBIN_BANDS):
        out[b] = aperture(d["rubin_img"][k], d["rubin_var"][k], rx, ry, 0.2, radius)
    for b in MER_BANDS:
        out[b] = aperture(d["mer_img"][b], d["mer_var"][b], x_mer, y_mer, 0.1, radius)
    for b in NAT_BANDS:
        out[b + "n"] = aperture(d["nat_img"][b], d["nat_var"][b], nx, ny, 0.3, radius)
    return out


def do_tile(tile):
    wide, deep = _B.load(tile, "wide"), _B.load(tile, "deep")
    inj_rows, real_rows = [], []
    for row in _B.injections(tile).itertuples():
        for radius in RADII:
            for b, (f, e) in measure(wide, row.x, row.y, radius).items():
                inj_rows.append((radius, row.inj_id, b, f, e))
    s = _B.src[(_B.src.tile == tile) & (_B.src.sig_deep >= 15) & (_B.src.inj_arcsec >= 5)]
    for row in s.itertuples():
        for radius in RADII:
            mw, md = measure(wide, row.x, row.y, radius), measure(deep, row.x, row.y, radius)
            for b in mw:
                real_rows.append((radius, row.src_id, b, mw[b][0], md[b][0]))
    return inj_rows, real_rows


def main():
    global _B, RADII
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, nargs="+", default=list(RADII))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--bench", default=str(BENCH))
    a = ap.parse_args()
    RADII = tuple(a.radius)
    _B = Benchmark(a.bench)
    with Pool(a.workers) as pool:
        res = pool.map(do_tile, _B.tiles, chunksize=2)
    inj = pd.DataFrame([r for t in res for r in t[0]], columns=["radius", "inj_id", "band", "flux", "flux_err"])
    real = pd.DataFrame([r for t in res for r in t[1]], columns=["radius", "src_id", "band", "flux_wide", "flux_deep"])
    out = _B.root / "results"
    out.mkdir(exist_ok=True)
    for radius in RADII:
        inj[inj.radius == radius].drop(columns="radius").to_csv(out / f"aperture_r{radius:g}_inj.csv", index=False)
        real[real.radius == radius].drop(columns="radius").to_csv(out / f"aperture_r{radius:g}_real.csv", index=False)
    print(f"wrote {out}: {len(inj)} injection rows, {len(real)} real rows")


if __name__ == "__main__":
    main()
