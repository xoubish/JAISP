"""Purity test of the line finder without truth: detect lines in some dithers, confirm in the others.

A real line of a source sits at the same wavelength in every dither; noise spikes, zeroth orders and lines of
neighbours do not (the two grism directions put contaminants on opposite sides).  "chance" is the same
confirmation test at wavelengths shifted by +-40 samples, i.e. what a non-line would give on that trace.

Compared: morphology template (source VIS image), point-source template, and the SIR 1D spectra (XTRACT)
passed through the same continuum removal + 1D matched filter.
"""
import argparse
import glob
import warnings
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "data/sir_edff"


def zscore(num, den):
    """Per-(source, dither) robust normalisation of S/N; returns z and inverse flux error a (0 where no data)."""
    sn = num / np.sqrt(den)
    ok = np.isfinite(sn) & (den > 0)
    sn = np.where(ok, sn, np.nan)
    med = np.nanmedian(sn, -1, keepdims=True)
    mad = 1.4826 * np.nanmedian(np.abs(sn - med), -1, keepdims=True)
    mad = np.maximum(mad, 1.0)                      # never claim less noise than the variance map
    z = (sn - med) / mad
    a = np.sqrt(np.where(ok, den, 0.0)) / mad
    return np.where(ok, z, 0.0), np.where(ok, a, 0.0)


def combine(z, a, sel, zmin=None):
    """Optimal combination over the dithers in `sel`: (n, L) significance and number of dithers contributing.
    With zmin, every dither must itself show z > zmin within +-1 sample (kills single-frame artefacts)."""
    A = a[:, sel]; Z = z[:, sel]
    s = (A * Z).sum(1) / np.sqrt(np.maximum((A ** 2).sum(1), 1e-30))
    s = np.where((A > 0).sum(1) > 0, s, 0.0)
    if zmin is not None and len(sel) > 1:
        s = np.where((maximum_filter1d(Z, 3, axis=-1) > zmin).all(1), s, 0.0)
    return s, (A > 0).sum(1)


def peaks(S, thr, sep=6):
    """Local maxima above thr: arrays (source index, sample index, value)."""
    mx = maximum_filter1d(S, 2 * sep + 1, axis=-1)
    i, j = np.where((S >= mx) & (S > thr))
    return i, j, S[i, j]


def confirm(SB, nB, i, j, thr, tol=2, shift=0):
    """Fraction of detections (i, j) with coverage in B whose B significance within +-tol exceeds thr."""
    L = SB.shape[1]; jj = j + shift
    ok = (jj - tol >= 0) & (jj + tol < L)
    ok[ok] &= nB[i[ok], jj[ok]] == nB.max()
    if ok.sum() == 0:
        return np.nan, 0
    best = np.max([SB[i[ok], jj[ok] + t] for t in range(-tol, tol + 1)], 0)
    return float((best > thr).mean()), int(ok.sum())


def sir_arrays(ids, dithers, det="23", sigma=1.5, medwidth=61):
    """SIR 1D spectra -> (n, nd, L) 'num' and 'den' equivalents after continuum removal + Gaussian matched filter."""
    n = len(ids); L = 531
    num = np.full((n, len(dithers), L), np.nan); den = np.full((n, len(dithers), L), np.nan)
    for a, d in enumerate(dithers):
        fs = sorted(glob.glob(str(BASE / f"products/3025/xtract/EUC_SIR_W-XTRACT_3025-{d}-DET_{det}_*.h5")))
        if not fs:
            continue
        with h5py.File(fs[-1], "r") as xt:
            es = xt["Extracted Spectra"]
            for k, sid in enumerate(ids):
                if sid not in es or f"DET_{det}" not in es[sid] or "DATA/1D/Science" not in es[sid][f"DET_{det}"]:
                    continue
                g = es[sid][f"DET_{det}"]["DATA/1D"]
                s = np.array(g["Science"])[0].astype(float); v = np.array(g["Variance"])[0].astype(float)
                bad = ((np.array(g["Mask"])[0] & 1) > 0) | ~np.isfinite(s) | ~np.isfinite(v) | (v <= 0)
                if (~bad).sum() < 50 or len(s) != L:
                    continue
                s = np.where(bad, np.nan, s)
                fill = np.where(bad, np.nanmedian(s), s)
                r = fill - median_filter(fill, medwidth, mode="nearest")
                w = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, v))
                # 1D matched filter with a unit-sum Gaussian g: num = sum r w g, den = sum w g^2
                gk = np.exp(-0.5 * (np.arange(-6, 7) / sigma) ** 2); gk /= gk.sum()
                nn = np.convolve(r * w, gk, "same"); dd = np.convolve(w, gk ** 2, "same")
                good = dd > 0
                num[k, a, good] = nn[good]; den[k, a, good] = dd[good]
    return num, den


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_det23")
    ap.add_argument("--cthr", type=float, default=2.5, help="confirmation threshold in the held-out dithers")
    ap.add_argument("--zmin", type=float, default=1.5, help="every detection dither must show at least this z")
    args = ap.parse_args()
    d = np.load(REPO / f"experiments/grism/line_finder{args.tag}.npz")
    dith = list(d["dithers"]); ids = [str(i) for i in d["ids"]]
    methods = {}
    for m, name in enumerate(d["templates"]):
        methods[str(name)] = zscore(d["num"][m].astype(float), d["den"][m].astype(float))
    sn, sd = sir_arrays(ids, dith)
    methods["SIR 1D"] = zscore(sn, sd)
    has_sir = np.isfinite(sn).any(-1)                # (n, nd)

    splits = {"detect d0+d1 -> confirm d2+d3": ([0, 1], [2, 3]),
              "detect d0+d2 (RGS000) -> confirm d1+d3 (RGS180)": ([0, 2], [1, 3]),
              "detect d0 -> confirm d3 (opposite grism)": ([0], [3]),
              "detect d0 -> confirm d2 (same grism, tilt 4 deg)": ([0], [2])}
    for sname, (A, B) in splits.items():
        print(f"\n== {sname}")
        ia = [dith.index(x) for x in A]; ib = [dith.index(x) for x in B]
        for name, (z, a) in methods.items():
            if name == "SIR 1D" and (1 in A or 1 in B):
                continue
            SA, nA = combine(z, a, ia, args.zmin); SB, nB = combine(z, a, ib)
            # same sources for every method: those with SIR spectra in all dithers of the split when SIR can run
            use = np.ones(len(ids), bool)
            if 1 not in A + B:
                use = has_sir[:, ia + ib].all(1)
            SA = np.where(use[:, None] & (nA == len(ia)), SA, 0.0)
            for thr in (4.0, 5.0, 7.0):
                i, j, v = peaks(SA, thr)
                c, nc = confirm(SB, nB, i, j, args.cthr)
                ch = np.nanmean([confirm(SB, nB, i, j, args.cthr, shift=s)[0] for s in (-40, 40)])
                pur = (c - ch) / (1 - ch) if nc else np.nan
                print(f"  {name:8s} S/N>{thr:.0f}: {nc:5d} lines, confirmed {c:.2f}, chance {ch:.2f} -> real fraction >= {pur:.2f}, "
                      f"confirmed lines {int(round(c * nc))}")


if __name__ == "__main__":
    main()
