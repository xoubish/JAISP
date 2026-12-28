#!/usr/bin/env python3
"""NISP Y/J/H tiles at NISP's own pixel scale (0.3"/px) from Euclid DR1 NIR stacks.

The MER mosaics used by `cut_euclid_dr1.py` resample NISP to the 0.1" VIS grid.
This script instead starts from the NIR-level per-observation stacked frames
(`dr1/NIR/<obsid>/EUC_NIR_W-STK-IMAGE_<band>-<obsid>_*.fits`; SCI/RMS/DQ
extensions, ~0.297"/px, microJy with ZPAB 23.9, background subtracted, one
frame per visit, each on its own rotated grid) and writes, for every Rubin tile
centre, a north-up 360x360 tile at 0.3"/px (108", the footprint of the 1084 px
MER tiles).

Every visit covering the tile is resampled once (cubic spline) onto that grid.
Two depths come out of the same resampling, so they differ only in depth:

    wide : one visit (the lowest obsid that fully covers the tile in Y, J and H)
    deep : inverse-variance weighted mean of all visits

Output `<tile_id>_nisp.npz`, per band b in {Y,J,H}:
    img_b (360,360) float32 microJy/pixel   var_b (360,360) float32
    wcs_b str   pixel_scale_b float64   nvisit_b int   obsids_b str (comma list)
plus ra_center, dec_center, tile_id. Pixels with no valid data are NaN.

--align-rubin puts the tile on the pixel grid of its Rubin tile instead of a
north-up grid (the Rubin tract grid is rotated by up to ~1 deg in EDF-S, i.e.
~1" across a tile): same axes, 1.5x the Rubin pixel (0.3"), 362x362 px, centred
on the Rubin tile centre. NISP pixel n and Rubin pixel r (0-based centres) are
related by  r - 255.5 = 1.5 * (n - 180.5),  so NISP pixel edges coincide with
Rubin pixel edges every 3 Rubin px (at r = 0.5, 3.5, ...), symmetric about the
centre: flips and 90-degree rotations of the whole tile keep the relation.

--fill-wide-holes: pixels with no valid data in the chosen wide visit (flagged
pixels, ~1% of a tile) are taken from the other visits, most complete first, so
every pixel is still at single-visit depth; nfill_<b> counts them.

Usage:
    python io/cut_euclid_dr1_nisp_native.py \
        --rubin-dir data/rubin_tiles_edfs_b_dp2 \
        --frames /stage/.../euclid_dr1/logs/nir_stk_rows.csv \
        --nir-root /stage/.../euclid_dr1/NIR \
        --out-prefix data/euclid_tiles_edfs_b_dr1_nisp03 --workers 12
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation, map_coordinates

BANDS = ("Y", "J", "H")
NPIX = 360
SCALE = 0.3  # arcsec/pixel
RMS_MAX = 1e3  # the stacks flag dead pixels with rms = 1e8

_FRAMES = None   # list of dicts, set in each worker
_OPEN = {}


NPIX_ALIGNED = 362
RUBIN_PX_PER_NISP_PX = 1.5
RUBIN_TILE_PX = 512


def rubin_grid_wcs(rubin_hdr):
    """Rubin tile WCS at 1.5x the pixel size, NPIX_ALIGNED px, same centre."""
    w = WCS(rubin_hdr)
    out = w.deepcopy()
    r_ref = np.asarray(w.wcs.crpix) - 1.0                      # 0-based Rubin pixel of the reference point
    n_ref = (NPIX_ALIGNED - 1) / 2.0 + (r_ref - (RUBIN_TILE_PX - 1) / 2.0) / RUBIN_PX_PER_NISP_PX
    out.wcs.crpix = n_ref + 1.0
    out.wcs.cd = w.wcs.cd * RUBIN_PX_PER_NISP_PX
    return out


def target_wcs(ra, dec):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [(NPIX + 1) / 2.0, (NPIX + 1) / 2.0]
    w.wcs.cdelt = [-SCALE / 3600.0, SCALE / 3600.0]
    return w


def load_frames(table, nir_root):
    """One entry per stacked frame: band, obsid, path, WCS, shape, pixel area."""
    frames = []
    with open(table) as fh:
        for r in csv.DictReader(fh):
            uri = r["uri"]
            path = os.path.join(nir_root, uri[uri.index("NIR/") + 4:])
            if not os.path.exists(path) or (
                    r.get("contentlength") and os.path.getsize(path) != int(r["contentlength"])):
                continue  # missing or still downloading
            hdr = fits.getheader(path, "SCI")
            w = WCS(hdr)
            frames.append({
                "band": r["energy_bandpassname"], "obsid": int(hdr_obsid(path)),
                "path": path, "wcs": w, "shape": (hdr["NAXIS2"], hdr["NAXIS1"]),
                "area": abs(np.linalg.det(w.pixel_scale_matrix)) * 3600.0 ** 2,
                "zp": float(hdr.get("ZPAB", 23.9)),
            })
    return frames


def hdr_obsid(path):
    return Path(path).parent.name


def read_centres(rubin_dir):
    man = Path(rubin_dir) / "manifest.csv"
    if man.exists():
        with open(man) as fh:
            return [(Path(r["file"]).name.removesuffix(".npz"),
                     float(r["ra_center"]), float(r["dec_center"])) for r in csv.DictReader(fh)]
    out = []
    for f in sorted(glob.glob(str(Path(rubin_dir) / "tile_*.npz"))):
        with np.load(f, allow_pickle=True) as d:
            out.append((Path(f).stem, float(d["ra_center"]), float(d["dec_center"])))
    return out


def _hdul(path):
    if path not in _OPEN:
        _OPEN[path] = fits.open(path, memmap=True, do_not_scale_image_data=True)
    return _OPEN[path]


def resample(frame, ra, dec):
    """(img, var) of one visit on the target grid, NaN where invalid; None if no overlap."""
    ny, nx = frame["shape"]
    sx, sy = frame["wcs"].all_world2pix(ra, dec, 0)
    x0, x1 = int(np.floor(sx.min())) - 3, int(np.ceil(sx.max())) + 4
    y0, y1 = int(np.floor(sy.min())) - 3, int(np.ceil(sy.max())) + 4
    cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, nx), max(y0, 0), min(y1, ny)
    if cx1 - cx0 < 8 or cy1 - cy0 < 8:
        return None
    h = _hdul(frame["path"])
    sci = np.zeros((y1 - y0, x1 - x0), np.float32)
    rms = np.full(sci.shape, np.inf, np.float32)
    dq = np.ones(sci.shape, bool)
    sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
    sci[sl] = h["SCI"].section[cy0:cy1, cx0:cx1]
    rms[sl] = h["RMS"].section[cy0:cy1, cx0:cx1]
    # DQ is stored unsigned via BZERO; raw value -2**31 is flag 0
    dq[sl] = h["DQ"].section[cy0:cy1, cx0:cx1] != -2 ** 31
    bad = dq | ~np.isfinite(rms) | (rms <= 0) | (rms > RMS_MAX) | ~np.isfinite(sci)
    sci[bad] = 0.0
    var = np.where(bad, 0.0, rms.astype(np.float64) ** 2).astype(np.float32)
    coords = np.array([sy - y0, sx - x0])
    badfrac = map_coordinates(binary_dilation(bad, iterations=2).astype(np.float32),
                              coords, order=1, mode="constant", cval=1.0)
    scale = (SCALE ** 2) / frame["area"]            # flux per (larger) output pixel
    scale *= 10 ** (-0.4 * (frame["zp"] - 23.9))
    img = map_coordinates(sci, coords, order=3, mode="constant", cval=0.0) * scale
    v = map_coordinates(var, coords, order=1, mode="constant", cval=0.0) * scale ** 2
    ok = (badfrac < 1e-3) & (v > 0)
    if not ok.any():
        return None
    img = np.where(ok, img, np.nan).astype(np.float32)
    v = np.where(ok, v, np.nan).astype(np.float32)
    return img, v


def stack(pairs):
    w = np.array([np.where(np.isfinite(v), 1.0 / v, 0.0) for _, v in pairs], np.float64)
    s = np.array([np.nan_to_num(i) for i, _ in pairs], np.float64)
    wsum = w.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        img = (w * s).sum(0) / wsum
        var = 1.0 / wsum
    img[wsum == 0] = np.nan
    var[wsum == 0] = np.nan
    return img.astype(np.float32), var.astype(np.float32)


def do_tile(task):
    tile_id, ra0, dec0, cand, out_wide, out_deep, rubin_dir, fill = task
    fw, fd = out_wide / f"{tile_id}_nisp.npz", out_deep / f"{tile_id}_nisp.npz"
    if fw.exists() and fd.exists():
        return tile_id, -1, -1
    if rubin_dir is not None:
        with np.load(Path(rubin_dir) / f"{tile_id}.npz", allow_pickle=True) as r:
            tw = rubin_grid_wcs(r["wcs_hdr"].item())
        npix = NPIX_ALIGNED
    else:
        tw = target_wcs(ra0, dec0)
        npix = NPIX
    yy, xx = np.mgrid[0:npix, 0:npix]
    ra, dec = tw.all_pix2world(xx, yy, 0)
    per = {b: {} for b in BANDS}                    # band -> obsid -> (img, var)
    for k in cand:
        f = _FRAMES[k]
        r = resample(f, ra, dec)
        if r is not None:
            per[f["band"]][f["obsid"]] = r
    if not any(per.values()):
        return tile_id, 0, 0                       # no NISP coverage: write nothing
    hdr = tw.to_header_string()
    base = {"ra_center": np.float64(ra0), "dec_center": np.float64(dec0),
            "tile_id": np.bytes_(tile_id)}
    if rubin_dir is not None:
        base["aligned_to"] = np.str_("rubin_tile_grid")
    # wide: one visit, the same for all bands where possible, most complete first
    common = set.intersection(*[set(per[b]) for b in BANDS]) if all(per.values()) else set()

    def completeness(o, bands=BANDS):
        return min(np.isfinite(per[b][o][0]).mean() for b in bands)

    pick = max(sorted(common), key=completeness) if common else None
    wide, deep = dict(base), dict(base)
    nmin = 10 ** 9
    for b in BANDS:
        if not per[b]:
            nmin = 0
            continue
        o = pick if pick is not None else max(sorted(per[b]), key=lambda o: completeness(o, (b,)))
        wimg, wvar = per[b][o]
        if fill:
            wimg, wvar = wimg.copy(), wvar.copy()
            n0 = int(np.isnan(wimg).sum())
            for o2 in sorted((k for k in per[b] if k != o), key=lambda k: -completeness(k, (b,))):
                hole = np.isnan(wimg)
                if not hole.any():
                    break
                use = hole & np.isfinite(per[b][o2][0])
                wimg[use], wvar[use] = per[b][o2][0][use], per[b][o2][1][use]
            wide[f"nfill_{b}"] = np.int32(n0 - int(np.isnan(wimg).sum()))
        for dst, (img, var), obs in ((wide, (wimg, wvar), [o]),
                                     (deep, stack(list(per[b].values())), sorted(per[b]))):
            dst[f"img_{b}"], dst[f"var_{b}"] = img, var
            dst[f"wcs_{b}"] = hdr
            dst[f"pixel_scale_{b}"] = np.float64(SCALE)
            dst[f"nvisit_{b}"] = np.int32(len(obs))
            dst[f"obsids_{b}"] = np.str_(",".join(map(str, obs)))
        nmin = min(nmin, len(per[b]))
    for fn, d in ((fw, wide), (fd, deep)):
        tmp = fn.with_name("." + fn.name + ".tmp.npz")
        np.savez_compressed(tmp, **d)
        os.replace(tmp, fn)
    return tile_id, nmin, (0 if pick is None else 1)


def _init(frames):
    global _FRAMES
    _FRAMES = frames


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rubin-dir", required=True)
    ap.add_argument("--frames", required=True, help="CSV of stacked frames (uri, energy_bandpassname)")
    ap.add_argument("--nir-root", required=True, help=".../euclid_dr1/NIR")
    ap.add_argument("--out-prefix", required=True, help="writes <prefix>_wide and <prefix>_deep")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fill-wide-holes", action="store_true",
                    help="fill invalid pixels of the wide (one-visit) tile from other single visits")
    ap.add_argument("--align-rubin", action="store_true",
                    help="put each tile on the pixel grid of its Rubin tile (1.5x the Rubin pixel, 362 px)")
    args = ap.parse_args()

    out_wide, out_deep = Path(args.out_prefix + "_wide"), Path(args.out_prefix + "_deep")
    out_wide.mkdir(parents=True, exist_ok=True)
    out_deep.mkdir(parents=True, exist_ok=True)
    frames = load_frames(args.frames, args.nir_root)
    centres = read_centres(args.rubin_dir)
    if args.limit:
        step = max(len(centres) // args.limit, 1)
        centres = centres[::step][: args.limit]
    ra = np.array([c[1] for c in centres])
    dec = np.array([c[2] for c in centres])
    # candidate frames per tile: tile centre within the frame plus a margin
    cand = [[] for _ in centres]
    margin = 0.5 * NPIX * SCALE * 1.5 / 0.297
    for k, f in enumerate(frames):
        x, y = f["wcs"].all_world2pix(ra, dec, 0)
        ny, nx = f["shape"]
        for i in np.nonzero((x > -margin) & (x < nx + margin) & (y > -margin) & (y < ny + margin))[0]:
            cand[i].append(k)
    print(f"{len(frames)} frames, {len(centres)} tiles, "
          f"median {int(np.median([len(c) for c in cand]))} candidate frames/tile", flush=True)
    tasks = [(c[0], c[1], c[2], cand[i], out_wide, out_deep, args.rubin_dir if args.align_rubin else None,
              args.fill_wide_holes)
             for i, c in enumerate(centres)]
    t0, n, nv, nopick = time.time(), 0, [], 0
    with Pool(args.workers, initializer=_init, initargs=(frames,)) as pool:
        for tile_id, nmin, picked in pool.imap_unordered(do_tile, tasks, chunksize=4):
            n += 1
            if nmin >= 0:
                nv.append(nmin)
                nopick += picked == 0
            if n % 200 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    if nv:
        print(f"DONE {len(nv)} written; visits per tile (min over bands): min {min(nv)}, "
              f"median {int(np.median(nv))}, max {max(nv)}; tiles with a band missing: "
              f"{sum(v == 0 for v in nv)}; tiles without one common wide visit: {nopick}", flush=True)
    else:
        print("DONE nothing to write", flush=True)


if __name__ == "__main__":
    main()
