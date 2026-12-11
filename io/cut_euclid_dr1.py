#!/usr/bin/env python3
"""Cut Euclid DR1 tiles from locally downloaded MER mosaics, on the Rubin tile grid.

DR1 counterpart of `refetch_euclid_q1.py`. The MER background-subtracted
mosaics and their rms maps are downloaded once from the public bucket
(`s3://nasa-irsa-euclid-dr1/dr1/MER/<tile>/{VIS,NISP}/`) and this script cuts a
fixed 1084x1084 box (0.1"/px) centred on every Rubin tile centre, writing the
same NPZ schema as the Q1 product:

    ra_center, dec_center (float64), tile_id (bytes), euclid_tile_id (str)
    and per band b in {VIS,Y,J,H}:
        img_b   (1084,1084) float32   science cutout, native units
        var_b   (1084,1084) float32   rms^2 (bad rms -> nan)
        wcs_b   str                   FITS header string of the cutout WCS
        pixel_scale_b (float64)       arcsec/pix
        magzero_b (float64)           MAGZERO of the source mosaic

Units. Cutouts keep the mosaic's native units, which are the same as in the Q1
tiles used so far (VIS ADU/s, MAGZERO 24.5; NISP e-/s, MAGZERO ~30; checked:
DR1 wide-depth noise equals Q1 noise in these units). MAGZERO is stored per
band. --microjy rescales by 10**(-0.4*(MAGZERO-23.9)) instead.

Depth. Over the Euclid deep fields the bucket holds two kinds of MER tile:
`101xxxxxx` (deep, ~17', 10200 px) and `102xxxxxx` (wide grid, ~32', 19200 px).
--survey picks which set to cut from, so the same Rubin tiles can be paired
with deep-depth or wide-depth Euclid imaging.

Alignment. By default the box is cut straight out of the MER mosaic, so the
tile keeps the MER pixel grid. Each MER tile and each Rubin tract has its own
tangent point, so away from the equator the two grids are rotated against each
other (up to ~1 deg in EDF-S, i.e. >1" across a tile). --align-rubin instead
resamples the mosaic once (cubic spline) onto the Rubin tile's own grid at
half the Rubin pixel size, with the Q1 convention euclid_px = 2*rubin_px + 30.5
(a 30 px margin on every side), so Rubin pixel r covers Euclid pixels 2r+30
and 2r+31 exactly. The rms map is resampled bilinearly.

Usage:
    python io/cut_euclid_dr1.py --survey deep \
        --rubin-dir data/rubin_tiles_edfs_b_dp2 \
        --mosaic-root /stage/irsa-jointproc-data00/JAISP/euclid_dr1/MER \
        --out-dir data/euclid_tiles_edfs_b_dr1_deep --workers 8
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

BANDS = ("VIS", "Y", "J", "H")
CUTOUT_PX = 1084
HALF = CUTOUT_PX // 2
ZP_OUT = 23.9  # microJy
TILE_PREFIX = {"deep": "101", "wide": "102"}

SCI_RE = re.compile(r"EUC_MER_BGSUB-MOSAIC-(VIS|NIR-[YJH])_TILE(\d+)-")
RMS_RE = re.compile(r"EUC_MER_MOSAIC-(VIS|NIR-[YJH])-RMS_TILE(\d+)-")


def _band(tag: str) -> str:
    return "VIS" if tag == "VIS" else tag.split("-")[1]


def index_mosaics(root: Path, survey: str) -> dict:
    """{mer_tile: {"sci": {band: path}, "rms": {band: path}, "wcs", "shape"}}"""
    out = {}
    for d in sorted(glob.glob(str(root / f"{TILE_PREFIX[survey]}*"))):
        sci, rms = {}, {}
        for f in glob.glob(os.path.join(d, "*", "*.fits")):
            name = os.path.basename(f)
            for rx, dest in ((SCI_RE, sci), (RMS_RE, rms)):
                m = rx.match(name)
                if m:
                    b = _band(m.group(1))
                    if b in dest:
                        sys.exit(f"two {b} mosaics in {d}; keep one version per tile")
                    dest[b] = f
        if "VIS" not in sci:
            continue
        hdr = fits.getheader(sci["VIS"])
        out[os.path.basename(d)] = {
            "sci": sci, "rms": rms, "wcs": WCS(hdr),
            "shape": (hdr["NAXIS2"], hdr["NAXIS1"]),
        }
    return out


def read_centres(rubin_dir: Path, tile_table: str | None):
    """[(tile_id, ra, dec)] from a CSV (manifest.csv or a tile table) or the NPZ files."""
    table = tile_table or (rubin_dir / "manifest.csv" if rubin_dir else None)
    if table and Path(table).exists():
        with open(table) as fh:
            rows = list(csv.DictReader(l for l in fh if not l.startswith("#")))
        key = "tile_id" if "tile_id" in rows[0] else "file"
        return [(Path(r[key]).name.removesuffix(".npz"),
                 float(r["ra_center"]), float(r["dec_center"])) for r in rows]
    out = []
    for f in sorted(glob.glob(str(rubin_dir / "tile_*.npz"))):
        with np.load(f, allow_pickle=True) as d:
            out.append((Path(f).stem, float(d["ra_center"]), float(d["dec_center"])))
    return out


def assign(centres, mosaics):
    """For each centre pick the mosaic that contains it with the largest margin
    to the mosaic edge. Returns {mer_tile: [(tile_id, ra, dec, ix, iy)]}, n_missing."""
    ra = np.array([c[1] for c in centres])
    dec = np.array([c[2] for c in centres])
    best_m = np.full(len(centres), -np.inf)
    best_t = np.full(len(centres), "", dtype=object)
    best_xy = np.zeros((len(centres), 2))
    for name, m in mosaics.items():
        x, y = m["wcs"].all_world2pix(ra, dec, 0)
        ny, nx = m["shape"]
        margin = np.minimum.reduce([x, nx - 1 - x, y, ny - 1 - y])
        margin[~np.isfinite(margin)] = -np.inf
        up = margin > best_m
        best_m[up] = margin[up]
        best_t[up] = name
        best_xy[up, 0], best_xy[up, 1] = x[up], y[up]
    jobs = defaultdict(list)
    n_missing = 0
    for i, c in enumerate(centres):
        if best_m[i] < 0:
            n_missing += 1
            continue
        ix = int(round(best_xy[i, 0])) - HALF
        iy = int(round(best_xy[i, 1])) - HALF
        jobs[best_t[i]].append((c[0], c[1], c[2], ix, iy))
    return jobs, n_missing, best_m


def sanitize_rms(rms, huge=1e10):
    rms = np.array(rms, dtype=np.float32)
    rms[(~np.isfinite(rms)) | (rms <= 0) | (rms > huge)] = np.nan
    return rms


def _box(data, ix, iy):
    """CUTOUT_PX box with origin (ix, iy); NaN where it falls off the mosaic."""
    out = np.full((CUTOUT_PX, CUTOUT_PX), np.nan, dtype=np.float32)
    ny, nx = data.shape
    x0, x1 = max(ix, 0), min(ix + CUTOUT_PX, nx)
    y0, y1 = max(iy, 0), min(iy + CUTOUT_PX, ny)
    if x1 > x0 and y1 > y0:
        out[y0 - iy:y1 - iy, x0 - ix:x1 - ix] = data[y0:y1, x0:x1]
    return out


MARGIN = (CUTOUT_PX - 2 * 512) / 2 + 0.5   # euclid_px = 2 * rubin_px + MARGIN
PAD = 8


def rubin_grid_wcs(rubin_hdr: dict) -> WCS:
    """Rubin tile WCS re-sampled at half the pixel size with the tile margin."""
    w = WCS(rubin_hdr)
    out = w.deepcopy()
    out.wcs.crpix = 2.0 * (w.wcs.crpix - 1.0) + MARGIN + 1.0
    out.wcs.cd = w.wcs.cd / 2.0
    return out


def _resample(data, xs, ys, order):
    """Interpolate `data` (2-D mosaic, memmapped) at mosaic pixel coords xs, ys.
    Pixels outside the mosaic or touching non-finite input come back NaN."""
    from scipy.ndimage import map_coordinates, binary_dilation
    ny, nx = data.shape
    x0 = int(np.floor(xs.min())) - PAD; x1 = int(np.ceil(xs.max())) + PAD + 1
    y0 = int(np.floor(ys.min())) - PAD; y1 = int(np.ceil(ys.max())) + PAD + 1
    sub = np.full((y1 - y0, x1 - x0), np.nan, dtype=np.float32)
    cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, nx), max(y0, 0), min(y1, ny)
    if cx1 > cx0 and cy1 > cy0:
        sub[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = data[cy0:cy1, cx0:cx1]
    bad = ~np.isfinite(sub)
    coords = np.array([ys - y0, xs - x0])
    out = map_coordinates(np.where(bad, 0.0, sub), coords, order=order, mode="constant", cval=0.0)
    if bad.any():
        bad = binary_dilation(bad, iterations=2 if order > 1 else 1)
        hit = map_coordinates(bad.astype(np.float32), coords, order=1, mode="constant", cval=1.0) > 0
        out[hit] = np.nan
    return out.astype(np.float32)


def cut_mosaic_aligned(task):
    name, m, tiles, out_dir, native, overwrite, rubin_dir = task
    tiles = [t for t in tiles
             if overwrite or not (out_dir / f"{t[0]}_euclid.npz").exists()]
    if not tiles:
        return name, 0
    opened = {}
    for kind in ("sci", "rms"):
        for b, f in m[kind].items():
            hdul = fits.open(f, memmap=True)
            hdr = hdul[0].header
            opened[(kind, b)] = (hdul, WCS(hdr), float(hdr["MAGZERO"]))
    yy, xx = np.mgrid[0:CUTOUT_PX, 0:CUTOUT_PX].astype(np.float64)
    n = 0
    for tile_id, ra, dec, _, _ in tiles:
        with np.load(rubin_dir / f"{tile_id}.npz", allow_pickle=True) as r:
            wt = rubin_grid_wcs(r["wcs_hdr"].item())
        sky_ra, sky_dec = wt.all_pix2world(xx, yy, 0)
        hdr_str = wt.to_header_string()
        pscale = np.float64(np.mean(proj_plane_pixel_scales(wt)) * 3600.0)
        save = {
            "ra_center": np.float64(ra), "dec_center": np.float64(dec),
            "tile_id": np.bytes_(tile_id), "euclid_tile_id": np.str_(f"TILE{name}"),
            "aligned_to": np.str_("rubin_tile_grid"),
        }
        coords = {}
        for b in BANDS:
            if ("sci", b) not in opened:
                continue
            hdul, w, zp = opened[("sci", b)]
            key = (tuple(w.wcs.crpix), tuple(w.wcs.crval))
            if key not in coords:
                coords[key] = w.all_world2pix(sky_ra, sky_dec, 0)
            xs, ys = coords[key]
            scale = np.float32(1.0 if native else 10 ** (-0.4 * (zp - ZP_OUT)))
            save[f"img_{b}"] = _resample(hdul[0].data, xs, ys, 3) * scale
            save[f"wcs_{b}"] = hdr_str
            save[f"pixel_scale_{b}"] = pscale
            save[f"magzero_{b}"] = np.float64(zp)
            if ("rms", b) in opened:
                rhdul, _, rzp = opened[("rms", b)]
                rscale = np.float32(1.0 if native else 10 ** (-0.4 * (rzp - ZP_OUT)))
                rms = _resample(_SanitizedRms(rhdul[0].data), xs, ys, 1)
                save[f"var_{b}"] = (rms * rscale) ** 2
        tmp = out_dir / f".{tile_id}_euclid.tmp.npz"
        np.savez_compressed(tmp, **save)
        os.replace(tmp, out_dir / f"{tile_id}_euclid.npz")
        n += 1
    for hdul, _, _ in opened.values():
        hdul.close()
    return name, n


class _SanitizedRms:
    """View of an rms mosaic whose slices come back with bad values as NaN."""

    def __init__(self, data):
        self.data = data
        self.shape = data.shape

    def __getitem__(self, key):
        return sanitize_rms(self.data[key])


def cut_mosaic(task):
    name, m, tiles, out_dir, native, overwrite = task
    tiles = [t for t in tiles
             if overwrite or not (out_dir / f"{t[0]}_euclid.npz").exists()]
    if not tiles:
        return name, 0
    opened = {}
    for kind in ("sci", "rms"):
        for b, f in m[kind].items():
            hdul = fits.open(f, memmap=True)
            hdr = hdul[0].header
            zp = float(hdr["MAGZERO"])
            opened[(kind, b)] = (hdul, WCS(hdr), zp)
    n = 0
    for tile_id, ra, dec, ix, iy in tiles:
        save = {
            "ra_center": np.float64(ra), "dec_center": np.float64(dec),
            "tile_id": np.bytes_(tile_id), "euclid_tile_id": np.str_(f"TILE{name}"),
        }
        for b in BANDS:
            if ("sci", b) not in opened:
                continue
            hdul, w, zp = opened[("sci", b)]
            scale = np.float32(1.0 if native else 10 ** (-0.4 * (zp - ZP_OUT)))
            wc = w.deepcopy()
            wc.wcs.crpix = wc.wcs.crpix - np.array([ix, iy])
            save[f"img_{b}"] = _box(hdul[0].data, ix, iy) * scale
            save[f"wcs_{b}"] = wc.to_header_string()
            save[f"pixel_scale_{b}"] = np.float64(np.mean(proj_plane_pixel_scales(wc)) * 3600.0)
            save[f"magzero_{b}"] = np.float64(zp)
            if ("rms", b) in opened:
                rhdul, _, rzp = opened[("rms", b)]
                rscale = np.float32(1.0 if native else 10 ** (-0.4 * (rzp - ZP_OUT)))
                save[f"var_{b}"] = (sanitize_rms(_box(rhdul[0].data, ix, iy)) * rscale) ** 2
        tmp = out_dir / f".{tile_id}_euclid.tmp.npz"
        np.savez_compressed(tmp, **save)
        os.replace(tmp, out_dir / f"{tile_id}_euclid.npz")
        n += 1
    for hdul, _, _ in opened.values():
        hdul.close()
    return name, n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--survey", choices=list(TILE_PREFIX), required=True)
    ap.add_argument("--mosaic-root", required=True, help=".../euclid_dr1/MER")
    ap.add_argument("--rubin-dir", default=None, help="Rubin tile dir (manifest.csv or tile_*.npz)")
    ap.add_argument("--tile-table", default=None, help="CSV with tile_id/file, ra_center, dec_center")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--microjy", action="store_true", help="rescale to microJy (ZP 23.9) instead of native units")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--align-rubin", action="store_true",
                    help="resample onto the Rubin tile grid (needs --rubin-dir with the tile NPZs)")
    args = ap.parse_args()
    if not (args.rubin_dir or args.tile_table):
        ap.error("give --rubin-dir or --tile-table")

    if args.align_rubin and not args.rubin_dir:
        ap.error("--align-rubin needs --rubin-dir")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mosaics = index_mosaics(Path(args.mosaic_root), args.survey)
    centres = read_centres(Path(args.rubin_dir) if args.rubin_dir else None, args.tile_table)
    if args.limit:
        centres = centres[: args.limit]
    jobs, n_missing, margin = assign(centres, mosaics)
    n_partial = int(np.sum((margin >= 0) & (margin < HALF)))
    print(f"[{args.survey}] {len(mosaics)} mosaics, {len(centres)} Rubin tiles -> "
          f"{sum(map(len, jobs.values()))} to cut from {len(jobs)} mosaics; "
          f"{n_missing} outside coverage, {n_partial} partly off a mosaic edge", flush=True)

    tasks = [(name, {k: mosaics[name][k] for k in ("sci", "rms")}, tiles,
              out_dir, not args.microjy, args.overwrite) for name, tiles in jobs.items()]
    worker = cut_mosaic
    if args.align_rubin:
        worker = cut_mosaic_aligned
        tasks = [t + (Path(args.rubin_dir),) for t in tasks]
    t0, done = time.time(), 0
    with Pool(args.workers) as pool:
        for i, (name, n) in enumerate(pool.imap_unordered(worker, tasks)):
            done += n
            print(f"  [{i + 1}/{len(tasks)}] TILE{name}: {n} written "
                  f"(total {done}, {time.time() - t0:.0f}s)", flush=True)
    print(f"[{args.survey}] DONE {done} tiles in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
