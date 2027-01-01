"""Build the DR1 photometry benchmark on the foundation's held-out tiles.

1. donors: bright real sources cut from the DEEP tiles (all bands, all three grids), local background removed,
   multiplied by a smooth window (1 inside 2.5", 0 beyond 3.5"). The deep field is crowded (median neighbour
   distance 1.9"), so a donor only needs: no detection within 2.5", and every detection within 3.8" below 5% of
   its VIS peak; those faint neighbours are masked out of the stamp. The injected object IS the stamp, so its total
   flux per band is known exactly: scale * sum(stamp).
2. injections per tile, on the 0.6" lattice that keeps all grids registered:
     iso        alone: no detection within 2", none that would reach S/N 5 in the wide image within 4"
     pair       two injected objects 0.6"-3" apart, each with no detection within 2"
     near_real  one injected object 0.6"-3" from a real source that reaches S/N 5 in the wide image
   Significance = peak of the 1.5 px smoothed VIS image over its sky sigma. Every injection also records the
   distance and significance of its nearest real detection, so results can be cut by environment.
3. sources: every deep detection of the tiles with its neighbour distance and distance to the nearest injection,
   for the real-data test (flux from wide-depth input vs flux from deep input).

usage: python -m photometry.benchmark_dr1.build [--tiles logs/val_tiles_seed42.txt] [--out <dir>] [--workers 24]
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .data import (BENCH, MER_DIR, MER_BANDS, NAT_BANDS, NE, NN, NR, RUBIN_BANDS, S, box_origin_for, box_slices, load_raw,
                   mer_to_rubin, rubin_to_native)

MER_DEEP = MER_DIR["deep"]
LABELS = S / "detection_labels/vis_refined_labels_dr1_edfsb_deep_nisp03c300.pt"
W_IN, W_OUT = 2.5, 3.5               # window radii, arcsec
DONOR_CLEAR = 2.5                    # no other detection within this radius of a donor, arcsec
DONOR_FAINT = (3.8, 0.05)            # detections within 3.8" must be below 5% of the donor's smoothed VIS peak
NB_MASK = {"rubin": 1.2, "mer": 0.8, "nat": 1.0}   # radius (arcsec) masked around faint neighbours within 4.5"
DONOR_MIN_SIG, DONOR_MAX_SIG = 100.0, 2.0e4   # deep VIS significance of donors (upper cut: saturated stars)
CLEAR = 2.0                          # no real detection within this radius of an injected object, arcsec
WIDE_OVER_DEEP = 2.86                # VIS sky noise ratio wide/deep (measured on the held-out tiles)
MAX_SCALE = 0.2                      # stamp noise stays below 20% of the deep (and Rubin) noise
SNR_RANGE = (5.0, 150.0)             # target peak significance of an injected object in the wide VIS image
GROUP_SEP = 11.0                     # arcsec between injection groups
N_ISO, N_PAIR, N_NEAR = 8, 7, 7
_LAB = None


def labels():
    global _LAB
    if _LAB is None:
        _LAB = torch.load(LABELS, map_location="cpu", weights_only=False)["labels"]
    return _LAB


def radius_maps(x_mer, y_mer, r0x, r0y):
    """Distance (arcsec) of every box pixel from the source, in the three grids."""
    rx, ry = mer_to_rubin(x_mer), mer_to_rubin(y_mer)
    nx, ny = rubin_to_native(rx), rubin_to_native(ry)
    (_, _), (sey, sex), (sny, snx) = box_slices(r0x, r0y)
    g = lambda n, x0, y0, cx, cy, s: s * np.hypot(*np.meshgrid(np.arange(n) + x0 - cx, np.arange(n) + y0 - cy))
    return (g(NR, r0x, r0y, rx, ry, 0.2), g(NE, sex.start, sey.start, x_mer, y_mer, 0.1),
            g(NN, snx.start, sny.start, nx, ny, 0.3))


def window(rho):
    t = np.clip((rho - W_IN) / (W_OUT - W_IN), 0, 1)
    return (0.5 * (1 + np.cos(np.pi * t))).astype(np.float32)


def sm_sigma(img):
    """Sky sigma of the 1.5 px smoothed image (the significance scale of detection/eval_det1)."""
    sm = gaussian_filter(np.nan_to_num(img), 1.5)
    return 1.4826 * np.median(np.abs(sm - np.median(sm)))


def label_significance(tile, xy, vis=None):
    """Deep-VIS significance of every label: smoothed peak over the smoothed sky sigma."""
    if vis is None:
        vis = np.load(MER_DEEP / f"{tile}_euclid.npz", allow_pickle=True)["img_VIS"]
    sm = gaussian_filter(np.nan_to_num(vis.astype(np.float32)), 1.5)
    sig = 1.4826 * np.median(np.abs(sm - np.median(sm)))
    ix = np.clip(np.round(xy).astype(int), 0, sm.shape[0] - 1)
    return sm[ix[:, 1], ix[:, 0]] / sig


def donors_of_tile(tile):
    """Donor stamps of one tile: list of (meta dict, rubin (6,63,63), mer (4,126,126), native (3,42,42))."""
    L = labels()[tile]
    xy = np.asarray(L["xy"], float)
    if len(xy) < 3:
        return []
    deep = load_raw(tile, "deep")
    snr = label_significance(tile, xy, deep["mer_img"]["VIS"])
    tree = cKDTree(xy)
    d, _ = tree.query(xy, k=2)
    out = []
    for j in np.where((snr >= DONOR_MIN_SIG) & (snr <= DONOR_MAX_SIG) & (d[:, 1] * 0.1 >= DONOR_CLEAR))[0]:
        x, y = xy[j]
        nb = [k for k in tree.query_ball_point(xy[j], 45.0) if k != j]
        if any(np.hypot(*(xy[k] - xy[j])) * 0.1 < DONOR_FAINT[0] and snr[k] >= DONOR_FAINT[1] * snr[j] for k in nb):
            continue
        r0x, r0y = box_origin_for(x, y)
        if min(r0x, r0y) < 1 or max(r0x, r0y) + NR > 511:
            continue
        sr, se, sn = box_slices(r0x, r0y)
        rr, re, rn = radius_maps(x, y, r0x, r0y)
        nbm = [np.ones_like(rho, np.float32) for rho in (rr, re, rn)]          # neighbour masks per grid
        for k in nb:
            for m, rho_k, key in zip(nbm, radius_maps(xy[k, 0], xy[k, 1], r0x, r0y), ("rubin", "mer", "nat")):
                m *= np.clip((rho_k - NB_MASK[key]) / 0.3, 0, 1)
        cut = lambda img, sl, rho: _stamp(img[sl], rho) * nbm[{NR: 0, NE: 1, NN: 2}[rho.shape[0]]]
        try:
            ru = np.stack([cut(deep["rubin_img"][k], sr, rr) for k in range(6)])
            me = np.stack([cut(deep["mer_img"][b], se, re) for b in MER_BANDS])
            na = np.stack([cut(deep["nat_img"][b], sn, rn) for b in NAT_BANDS])
        except ValueError:
            continue
        vis = me[0]
        tot = vis.sum()
        if not tot > 0:
            continue
        edge = vis[(re > W_IN)].sum() / tot                       # light still present where the window cuts
        conc = vis[re < 0.3].sum() / tot                          # concentration: ~0.6 for stars, lower for galaxies
        if abs(edge) > 0.05:
            continue
        peak = gaussian_filter(vis, 1.5).max()
        out.append((dict(tile=tile, x=x, y=y, sig_deep=snr[j], n_masked=len(nb), r0x=r0x, r0y=r0y, conc=conc, edge=edge, peak_sm_vis=peak,
                         **{f"flux_{b}": ru[k].sum() for k, b in enumerate(RUBIN_BANDS)},
                         **{f"flux_{b}": me[k].sum() for k, b in enumerate(MER_BANDS)},
                         **{f"flux_{b}n": na[k].sum() for k, b in enumerate(NAT_BANDS)}), ru, me, na))
    return out


def _stamp(c, rho):
    c = np.asarray(c, np.float64)
    if not np.isfinite(c).all():
        raise ValueError("non-finite pixel")
    bg = np.median(c[(rho > 3.6) & (rho < 5.5)])
    return ((c - bg) * window(rho)).astype(np.float32)


def plan_tile(args):
    """Injection rows of one tile."""
    tile, seed, don = args
    rng = np.random.default_rng(seed)
    L = labels()[tile]
    xy = np.asarray(L["xy"], float).reshape(-1, 2)
    lsnr = label_significance(tile, xy) if len(xy) else np.zeros(0)      # deep-VIS significance
    tree = cKDTree(xy) if len(xy) else None
    bright = cKDTree(xy[lsnr >= 5 * WIDE_OVER_DEEP]) if (lsnr >= 5 * WIDE_OVER_DEEP).any() else None
    wide = load_raw(tile, "wide")
    sig_w = sm_sigma(wide["mer_img"]["VIS"])
    finite = {"r": np.isfinite(wide["rubin_img"]).all(0), "e": np.all([np.isfinite(wide["mer_img"][b]) for b in MER_BANDS], 0),
              "n": np.all([np.isfinite(wide["nat_img"][b]) for b in NAT_BANDS], 0)}
    del wide
    dpeak = don.peak_sm_vis.values
    dcx, dcy = don.x.values - (2 * don.r0x.values + 30), don.y.values - (2 * don.r0y.values + 30)   # centre inside the box

    def pick_donor():
        """Donor and scale for a target drawn log-uniform in wide-VIS peak significance."""
        target = np.exp(rng.uniform(*np.log(SNR_RANGE)))
        ok = np.where(target * sig_w / dpeak <= MAX_SCALE)[0]
        k = int(rng.choice(ok)) if len(ok) else int(np.argmax(dpeak))
        return k, float(min(target * sig_w / dpeak[k], MAX_SCALE))

    def box_ok(r0x, r0y):
        if min(r0x, r0y) < 1 or max(r0x, r0y) + NR > 511:
            return False
        sr, se, sn = box_slices(r0x, r0y)
        return bool(finite["r"][sr].all() and finite["e"][se].all() and finite["n"][sn].all())

    def place(k, r0x, r0y):
        return 2 * r0x + 30 + dcx[k], 2 * r0y + 30 + dcy[k]       # MER pixel of the injected object's centre

    rows, centres = [], []

    def far_from_groups(x, y):
        return all(np.hypot(x - cx, y - cy) * 0.1 >= GROUP_SEP for cx, cy in centres)

    def add(kind, group, k, scale, r0x, r0y, sep=np.nan, partner=""):
        x, y = place(k, r0x, r0y)
        dn, jn = tree.query([x, y]) if tree is not None else (np.inf, 0)
        rows.append(dict(tile=tile, group=group, kind=kind, donor=k, scale=scale, r0x=r0x, r0y=r0y, x=x, y=y,
                         snr_wide=scale * dpeak[k] / sig_w, sep=sep, partner=partner, real_nn_arcsec=dn * 0.1,
                         real_nn_sig_deep=lsnr[jn] if tree is not None else np.nan))

    OFFS = [(i, j) for i in range(-5, 6) for j in range(-5, 6) if 0.6 <= 0.6 * np.hypot(i, j) <= 3.0]
    group = 0
    for kind, n_want in (("near_real", N_NEAR), ("pair", N_PAIR), ("iso", N_ISO)):
        made = tries = 0
        while made < n_want and tries < 400:
            tries += 1
            k, scale = pick_donor()
            if kind == "near_real":
                if tree is None:
                    break
                j = int(rng.integers(len(xy)))
                if not (lsnr[j] >= 5 * WIDE_OVER_DEEP):
                    continue
                dn, _ = tree.query(xy[j], k=2)
                if dn[1] * 0.1 < CLEAR:                            # the real neighbour has no other detection within 2"
                    continue
                i, jj = OFFS[rng.integers(len(OFFS))]
                bx, by = box_origin_for(xy[j, 0] - dcx[k] + NE / 2 - 0.5, xy[j, 1] - dcy[k] + NE / 2 - 0.5)
                r0x, r0y = bx + 3 * i, by + 3 * jj
                if not box_ok(r0x, r0y):
                    continue
                x, y = place(k, r0x, r0y)
                sep = np.hypot(x - xy[j, 0], y - xy[j, 1]) * 0.1
                dd, _ = tree.query([x, y], k=2)
                if not (0.5 <= sep <= 3.2) or dd[1] * 0.1 < CLEAR or not far_from_groups(x, y):
                    continue
                add(kind, group, k, scale, r0x, r0y, sep=sep, partner=f"real:{j}")
                centres.append((x, y))
            else:
                r0x, r0y = (int(3 * rng.integers(0, 150) + 1) for _ in range(2))
                if not box_ok(r0x, r0y):
                    continue
                x, y = place(k, r0x, r0y)
                if (tree is not None and tree.query([x, y])[0] * 0.1 < CLEAR) or not far_from_groups(x, y):
                    continue
                if kind == "iso" and bright is not None and bright.query([x, y])[0] * 0.1 < 4.0:
                    continue
                if kind == "iso":
                    add(kind, group, k, scale, r0x, r0y)
                else:
                    k2, scale2 = pick_donor()
                    i, jj = OFFS[rng.integers(len(OFFS))]
                    bx, by = box_origin_for(x - dcx[k2] + NE / 2 - 0.5, y - dcy[k2] + NE / 2 - 0.5)
                    q0x, q0y = bx + 3 * i, by + 3 * jj
                    if not box_ok(q0x, q0y):
                        continue
                    x2, y2 = place(k2, q0x, q0y)
                    sep = np.hypot(x2 - x, y2 - y) * 0.1
                    if not (0.5 <= sep <= 3.2) or (tree is not None and tree.query([x2, y2])[0] * 0.1 < CLEAR):
                        continue
                    add(kind, group, k, scale, r0x, r0y, sep=sep, partner="inj:+1")
                    add(kind, group, k2, scale2, q0x, q0y, sep=sep, partner="inj:-1")
                centres.append((x, y))
            made += 1
            group += 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default=str(S / "logs/val_tiles_seed42.txt"))
    ap.add_argument("--out", default=str(BENCH))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-tiles", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20270101)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = [l.strip() for l in open(a.tiles) if l.strip()]
    if a.max_tiles:
        tiles = tiles[:a.max_tiles]
    labels()
    with Pool(a.workers) as pool:
        per_tile = pool.map(donors_of_tile, tiles, chunksize=2)
        flat = [d for t in per_tile for d in t]
        don = pd.DataFrame([d[0] for d in flat])
        don.insert(0, "donor", np.arange(len(don)))
        np.save(out / "donors_rubin.npy", np.stack([d[1] for d in flat]))
        np.save(out / "donors_mer.npy", np.stack([d[2] for d in flat]))
        np.save(out / "donors_nat.npy", np.stack([d[3] for d in flat]))
        don.to_csv(out / "donors.csv", index=False)
        print(f"donors: {len(don)} from {len(tiles)} tiles; concentration median {don.conc.median():.2f}", flush=True)
        rows = pool.map(plan_tile, [(t, a.seed + i, don) for i, t in enumerate(tiles)], chunksize=2)
    inj = pd.DataFrame([r for t in rows for r in t])
    inj.insert(0, "inj_id", np.arange(len(inj)))
    pid = inj.inj_id.astype(str)
    inj["partner"] = np.where(inj.partner == "inj:+1", "inj:" + (inj.inj_id + 1).astype(str),
                              np.where(inj.partner == "inj:-1", "inj:" + (inj.inj_id - 1).astype(str), inj.partner))
    for b in list(RUBIN_BANDS) + list(MER_BANDS) + [x + "n" for x in NAT_BANDS]:       # truth: total flux, image units
        inj[f"true_{b}"] = inj.scale.values * don[f"flux_{b}"].values[inj.donor.values]
    inj["donor_conc"] = don.conc.values[inj.donor.values]
    inj.to_csv(out / "injections.csv", index=False)
    print(inj.groupby("kind").size().to_string(), flush=True)
    # real sources of the same tiles
    src = []
    for t in tiles:
        L = labels()[t]
        xy = np.asarray(L["xy"], float)
        if not len(xy):
            continue
        d, _ = cKDTree(xy).query(xy, k=2)
        g = inj[inj.tile == t]
        di = cKDTree(g[["x", "y"]].values).query(xy)[0] * 0.1 if len(g) else np.full(len(xy), np.inf)
        src.append(pd.DataFrame(dict(tile=t, idx=np.arange(len(xy)), x=xy[:, 0], y=xy[:, 1], label_snr=np.asarray(L["snr"]), sig_deep=label_significance(t, xy),
                                     nn_arcsec=d[:, 1] * 0.1, inj_arcsec=di)))
    src = pd.concat(src, ignore_index=True)
    src.insert(0, "src_id", np.arange(len(src)))
    src.to_csv(out / "sources.csv", index=False)
    print(f"sources: {len(src)}; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
