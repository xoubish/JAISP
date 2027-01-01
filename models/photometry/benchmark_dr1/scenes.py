"""Shared tile-to-scene adapter for the model-fitting photometers (mixture, Tractor) on the DR1 benchmark.

Both methods get the same pixels, masks, variances, source list, positions and PSF kernels. This module is
numpy-only so that it also imports in the isolated Tractor environment (no torch there).

PSFs. The Q1 pipeline used archive GRID-PSF stamps for Euclid and one Gaussian per band for Rubin. The DR1 tiles are
resampled onto the Rubin tile grid (cubic, rotation up to 1 deg), so archive stamps do not describe them exactly, and
the GRID-PSF files are 0.4-1.5 GB per band and tile. Here every band uses an empirical PSF measured in the tiles
themselves: the star-like benchmark donors (0.8 <= conc <= 0.95, deep VIS significance >= 300) are cut from the deep
and from the wide tiles, background-subtracted, recentred and normalised; the kernel of a tile is the S/N^2-weighted,
clipped mean of the K nearest stars on the sky (one kernel per tile, band and depth). Rubin has a single depth.
    python -m photometry.benchmark_dr1.scenes --workers 24        # builds <bench>/work_common/psf_stars.npz

Source list of a tile: every deep detection of `sources.csv` plus the tile's injected objects. Detections closer
than 0.15" to a more significant one are dropped (the label list has near-duplicates, which make the fits singular).
Positions are the catalogue positions, converted with the exact grid relations of data.py.

`tile_inputs` returns the dict layout of self_supervised/detcat/prepare.py (`euclid_VIS__image`, `rubin__image`, ...),
so the existing `scene_for_source` and the Tractor runner work on it unchanged.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import shift as nd_shift
from scipy.spatial import cKDTree

from .data import BENCH, MER_BANDS, RUBIN_BANDS, Benchmark, box_slices, load_raw, mer_to_rubin

WORK = BENCH / "work_common"
PSF_LIB = WORK / "psf_stars.npz"
N_MER, N_RUBIN = 49, 25              # kernel size: +-2.4" in both grids (the donor window is 1 inside 2.5")
K_NEAREST = 30                       # stars per tile kernel
MIN_SNR = 30.0                       # a star enters a band's kernel only above this aperture S/N (relaxed if too few)
STAR_CONC, STAR_MIN_SIG = (0.80, 0.95), 300.0
DEDUP_ARCSEC = 0.15
RUBIN_BAD = 1 | 2 | 256              # BAD | SAT | NO_DATA in the DP1 bit values the DP2 ingest reproduces
_B = None


# ----------------------------------------------------------------------------------------------------------------
# empirical PSF library
# ----------------------------------------------------------------------------------------------------------------
def _centroid(img, x, y, sigma, iters=12):
    """Gaussian-weighted centroid started at (x, y); returns the start position if the weighted flux is not positive."""
    yy, xx = np.indices(img.shape)
    cx, cy = x, y
    for _ in range(iters):
        w = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)) * img
        s = w.sum()
        if not s > 0:
            return x, y
        nx, ny = (w * xx).sum() / s, (w * yy).sum() / s
        nx, ny = cx + 2 * (nx - cx), cy + 2 * (ny - cy)          # a Gaussian window halves the shift of a Gaussian core
        if np.hypot(nx - x, ny - y) > 3 * sigma:
            return x, y
        done = np.hypot(nx - cx, ny - cy) < 1e-3
        cx, cy = nx, ny
        if done:
            break
    return cx, cy


def _kernel(stamp, cx, cy, n):
    """n x n cut of `stamp` with (cx, cy) moved onto the central pixel (cubic shift), unit sum; None if it fails."""
    ix, iy = int(round(cx)), int(round(cy))
    h = n // 2
    if ix - h - 2 < 0 or iy - h - 2 < 0 or ix + h + 3 > stamp.shape[1] or iy + h + 3 > stamp.shape[0]:
        return None
    sub = stamp[iy - h - 2:iy + h + 3, ix - h - 2:ix + h + 3].astype(np.float64)
    sub = nd_shift(sub, (iy - cy, ix - cx), order=3, mode="constant")[2:-2, 2:-2]
    tot = sub.sum()
    return (sub / tot).astype(np.float32) if tot > 0 and np.isfinite(tot) else None


def _stars_of_tile(tile):
    """Per star of one tile: centred unit-sum kernels and aperture S/N for deep, wide (Euclid) and Rubin."""
    from .build import _stamp, radius_maps                     # torch-dependent module: only needed when building
    don = _B.donors[_B.donors.tile == tile]
    deep, wide = load_raw(tile, "deep"), load_raw(tile, "wide")
    w = WCS(fits.Header.fromstring(str(np.load(_mer_path(tile, "deep"), allow_pickle=True)["wcs_VIS"])))
    out = []
    for r in don.itertuples():
        sr, se, _ = box_slices(r.r0x, r.r0y)
        rr, re, _ = radius_maps(r.x, r.y, r.r0x, r.r0y)
        cxe, cye = r.x - se[1].start, r.y - se[0].start
        cxr, cyr = mer_to_rubin(r.x) - sr[1].start, mer_to_rubin(r.y) - sr[0].start
        rec = dict(donor=int(r.donor), sky=np.array(w.pixel_to_world_values(r.x, r.y), float), kern={}, snr={})
        try:
            ru = np.asarray(_B.st_rubin[r.donor], np.float64)      # the benchmark's own stamps: faint neighbours masked
            cx, cy = _centroid(ru[1:5].sum(0), cxr, cyr, 2.5)                       # one centre for all Rubin bands (g+r+i+z)
            for k, b in enumerate(RUBIN_BANDS):
                rec["kern"][("rubin", b)] = _kernel(ru[k], cx, cy, N_RUBIN)
                ap = rr < 1.2
                rec["snr"][("rubin", b)] = ru[k][ap].sum() / np.sqrt(deep["rubin_var"][k][sr][ap].sum())
            for depth, d in (("deep", deep), ("wide", wide)):
                me = ({b: np.asarray(_B.st_mer[r.donor, j], np.float64) for j, b in enumerate(MER_BANDS)} if depth == "deep"
                      else {b: _stamp(d["mer_img"][b][se], re) for b in MER_BANDS})
                cv = _centroid(me["VIS"], cxe, cye, 1.5)
                cn = _centroid(me["Y"] + me["J"] + me["H"], cxe, cye, 2.5)           # one centre for the three NISP bands
                for b in MER_BANDS:
                    c = cv if b == "VIS" else cn
                    rec["kern"][(depth, b)] = _kernel(me[b], c[0], c[1], N_MER)
                    ap = re < (0.5 if b == "VIS" else 1.0)
                    rec["snr"][(depth, b)] = me[b][ap].sum() / np.sqrt(d["mer_var"][b][se][ap].sum())
        except ValueError:                                                          # non-finite pixel in a stamp
            continue
        out.append(rec)
    return out


def _mer_path(tile, depth):
    from .data import MER_DIR
    return MER_DIR[depth] / f"{tile}_euclid.npz"


def build_psf_library(workers=24):
    """Star kernels of all tiles -> PSF_LIB (arrays `<set>_<band>` [n_star, n, n], `snr_<set>_<band>`, `sky`)."""
    global _B
    _B = Benchmark()
    d = _B.donors
    sel = (d.conc >= STAR_CONC[0]) & (d.conc <= STAR_CONC[1]) & (d.sig_deep >= STAR_MIN_SIG)
    _B.donors = d[sel]
    tiles = sorted(_B.donors.tile.unique())
    with Pool(workers) as pool:
        recs = [r for t in pool.map(_stars_of_tile, tiles, chunksize=2) for r in t]
    save = dict(sky=np.array([r["sky"] for r in recs]), donor=np.array([r["donor"] for r in recs]))
    for key in recs[0]["kern"]:
        n = N_RUBIN if key[0] == "rubin" else N_MER
        ok = np.array([r["kern"][key] is not None for r in recs])
        save[f"{key[0]}_{key[1]}"] = np.stack([r["kern"][key] if r["kern"][key] is not None else np.zeros((n, n), np.float32) for r in recs])
        save[f"snr_{key[0]}_{key[1]}"] = np.where(ok, np.nan_to_num([r["snr"][key] for r in recs]), 0.0)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PSF_LIB, **save)
    print(f"PSF library: {len(recs)} stars from {len(tiles)} tiles -> {PSF_LIB}")
    return save


class PsfLibrary:
    """Per-tile kernels from the K nearest stars with enough S/N in that band."""

    def __init__(self, path=PSF_LIB):
        with np.load(path) as z:
            self.z = {k: z[k] for k in z.files}
        ra, dec = np.deg2rad(self.z["sky"]).T
        self.unit = np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))

    def kernel(self, which, band, ra, dec):
        """(kernel, number of stars used, S/N floor used); `which` is 'deep', 'wide' or 'rubin'.

        S/N^2-weighted mean of the K nearest stars, after dropping pixels more than 4 robust sigma (across the
        stars) from their median; zero outside the 2.4" circle; unit sum."""
        snr, stamps = self.z[f"snr_{which}_{band}"], self.z[f"{which}_{band}"]
        for floor in (MIN_SNR, MIN_SNR / 3, 0.0):
            good = np.flatnonzero(snr > floor)
            if len(good) >= K_NEAREST:
                break
        a, b = np.deg2rad(ra), np.deg2rad(dec)
        v = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
        near = good[np.argsort(np.linalg.norm(self.unit[good] - v, axis=1))[:K_NEAREST]]
        st = stamps[near].astype(np.float64)
        med = np.median(st, axis=0)
        mad = 1.4826 * np.median(np.abs(st - med), axis=0) + 1e-12
        w = (snr[near] ** 2)[:, None, None] * (np.abs(st - med) <= 4 * mad)
        k = (w * st).sum(0) / np.maximum(w.sum(0), 1e-30)
        n = k.shape[0]
        yy, xx = np.indices(k.shape) - n // 2
        k[np.hypot(xx, yy) > n / 2] = 0.0
        return k / k.sum(), len(near), floor

    def for_tile(self, depth, ra, dec):
        out = {"euclid_" + b: self.kernel(depth, b, ra, dec)[0] for b in MER_BANDS}
        out.update({"rubin_" + b: self.kernel("rubin", b, ra, dec)[0] for b in RUBIN_BANDS})
        return out


def kernel_sigma(kernel):
    """Gaussian-equivalent sigma (pixels) of a kernel core, from its Gaussian-weighted second moment."""
    n = kernel.shape[0]
    yy, xx = np.indices(kernel.shape) - n // 2
    r2 = xx ** 2 + yy ** 2
    s = 1.5
    for _ in range(30):
        w = np.exp(-r2 / (2 * s * s)) * kernel
        m = (w * r2).sum() / w.sum() / 2                          # = s2 t2 / (s2 + t2) for a Gaussian of variance t2
        s_new = np.sqrt(m * s * s / max(s * s - m, 1e-6))
        s_new = float(np.clip(s_new, 0.3, n / 4))
        if abs(s_new - s) < 1e-4:
            break
        s = s_new
    return s


# ----------------------------------------------------------------------------------------------------------------
# tile inputs
# ----------------------------------------------------------------------------------------------------------------
def source_list(B, tile):
    """Sources of one tile: injections first, then the de-duplicated deep detections.

    Returns dict(x, y [MER px], is_inj, id [inj_id or src_id], sig [deep-VIS significance; injections: inf])."""
    inj = B.injections(tile)
    src = B.src[B.src.tile == tile]
    xy = src[["x", "y"]].to_numpy(float)
    sig = src.sig_deep.to_numpy(float)
    keep = np.ones(len(src), bool)
    if len(src) > 1:
        for i, j in cKDTree(xy).query_pairs(DEDUP_ARCSEC / 0.1):
            if keep[i] and keep[j]:
                keep[j if sig[i] >= sig[j] else i] = False
    return dict(x=np.r_[inj.x.to_numpy(float), xy[keep, 0]], y=np.r_[inj.y.to_numpy(float), xy[keep, 1]],
                is_inj=np.r_[np.ones(len(inj), bool), np.zeros(int(keep.sum()), bool)],
                id=np.r_[inj.inj_id.to_numpy(int), src.src_id.to_numpy(int)[keep]],
                sig=np.r_[np.full(len(inj), np.inf), sig[keep]], n_dropped=int((~keep).sum()))


def tile_inputs(B, tile, depth, lib, inject=True):
    """Fitting inputs of one tile at one Euclid depth, in the detcat `tile_inputs.npz` layout (all in memory)."""
    d = B.load(tile, depth, inject=inject)
    s = source_list(B, tile)
    with np.load(_mer_path(tile, depth), allow_pickle=True) as e:
        wcs_e = str(e["wcs_VIS"])
    from .data import RUBIN_DIR
    with np.load(RUBIN_DIR / f"{tile}.npz", allow_pickle=True) as r:
        wr = WCS(fits.Header(r["wcs_hdr"].item()))
    we = WCS(fits.Header.fromstring(wcs_e))
    pos_e = np.column_stack((s["x"], s["y"]))
    pos_r = mer_to_rubin(pos_e)
    sky = np.column_stack(we.pixel_to_world_values(*pos_e.T))
    check = np.abs(np.column_stack(wr.world_to_pixel_values(*sky.T)) - pos_r).max() if len(sky) else 0.0
    if check > 0.02:
        raise ValueError(f"{tile}: Rubin WCS and grid relation disagree by {check:.3f} px")
    ra0, dec0 = we.pixel_to_world_values(541.5, 541.5)
    kern = lib.for_tile(depth, float(ra0), float(dec0))
    out = dict(tile=tile, depth=depth, sky=sky, source=s["id"], is_inj=s["is_inj"], sig=s["sig"], n_dropped=s["n_dropped"],
               psf_sigma={b: kernel_sigma(k) for b, k in kern.items()})
    for b in MER_BANDS:
        k = "euclid_" + b
        im, var = d["mer_img"][b], d["mer_var"][b]
        mask = np.isfinite(im) & np.isfinite(var) & (var > 0)
        if mask.any():
            mask &= var < np.median(var[mask]) * 1e6
        out.update({k + "__image": im, k + "__variance": var, k + "__mask": mask, k + "__wcs": wcs_e, k + "__magzero": d["mer_zp"][b],
                    k + "__psf_stamps": kern[k][None].astype(np.float32), k + "__psf_sky": np.array([[float(ra0), float(dec0)]]),
                    k + "__positions": pos_e, k + "__kernel_index": np.zeros(len(pos_e), int)})
    im, var = d["rubin_img"], d["rubin_var"]
    mask = np.isfinite(im) & np.isfinite(var) & (var > 0) & ((d["rubin_mask"] & RUBIN_BAD) == 0)
    out.update({"rubin__image": im, "rubin__variance": var, "rubin__mask": mask, "rubin__wcs": wr.to_header().tostring(),
                "rubin__positions": pos_r, "rubin__scale_arcsec": 0.2,
                "rubin__psf_stamps": np.stack([kern["rubin_" + b] for b in RUBIN_BANDS]).astype(np.float32)})
    return out


def targets(B, inputs, min_sig=15.0, min_inj_arcsec=5.0, real_stride=1):
    """Indices (into the tile source list) to measure: all injections, and the real sources the scorer uses.

    real_stride > 1 keeps every n-th eligible real source in src_id order (deterministic thinning)."""
    src = B.src.set_index("src_id")
    idx_inj = np.flatnonzero(inputs["is_inj"])
    real = np.flatnonzero(~inputs["is_inj"])
    ids = inputs["source"][real]
    ok = (inputs["sig"][real] >= min_sig) & (src.inj_arcsec.reindex(ids).to_numpy() >= min_inj_arcsec)
    real = real[ok]
    return idx_inj, real[inputs["source"][real] % real_stride == 0]


def main():
    ap = argparse.ArgumentParser(description="Build the empirical PSF library of the benchmark tiles.")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    z = build_psf_library(a.workers)
    lib = PsfLibrary()
    for key in sorted(k for k in z if k.startswith("snr_")):
        name = key[4:]
        good = z[key] > MIN_SNR
        fw = [2.355 * kernel_sigma(k.astype(float)) for k in z[name][good][:200]]
        print(f"{name:10s} stars with S/N>{MIN_SNR:g}: {good.sum():4d}   FWHM px median {np.median(fw):.2f}  16-84% {np.percentile(fw, 16):.2f}-{np.percentile(fw, 84):.2f}")


if __name__ == "__main__":
    main()
