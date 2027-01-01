"""Scoring for the DR1 photometry benchmark.

A method hands in a long table with one row per (object, band):
    injections : inj_id, band, flux [, flux_err]          flux in the image units of that band's tile
    real       : src_id, band, flux_wide, flux_deep       the same method run on wide- and on deep-depth inputs
`band` is one of data.BAND_KEYS: u g r i z y (Rubin), VIS Y J H (MER grid), Yn Jn Hn (native NISP grid).

score_injections -> one row per (band, kind, bin): N, bias (median flux/true - 1), scatter (NMAD of flux/true),
                    outliers (fraction beyond 50%), and chi (NMAD of (flux - true) / flux_err) when errors are given.
score_colours    -> colour error (mag) for band pairs, same binning.
score_real       -> wide/deep flux ratio of real sources away from injections, by deep-VIS significance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SNR_BINS = (5, 8, 12, 20, 50, 200)
SEP_BINS = (0.5, 1.0, 1.5, 2.2, 3.2)
COLOURS = (("g", "i"), ("i", "VIS"), ("VIS", "H"), ("VIS", "Hn"), ("Y", "H"), ("Yn", "Hn"))


def nmad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def _stats(g):
    q = g.ratio.values
    out = dict(N=len(g), bias=np.nanmedian(q) - 1, scatter=nmad(q), outliers=np.nanmean(np.abs(q - 1) > 0.5))
    if "z" in g:
        out["chi"] = nmad(g.z.values)
    return pd.Series(out)


def _joined(inj, flux):
    m = flux.merge(inj, on="inj_id", how="inner")
    m["true"] = [getattr(r, f"true_{r.band}") for r in m.itertuples()]
    m["ratio"] = m.flux / m.true
    if "flux_err" in m:
        m["z"] = (m.flux - m.true) / m.flux_err
    m["snr_bin"] = pd.cut(m.snr_wide, SNR_BINS)
    m["sep_bin"] = pd.cut(m.sep, SEP_BINS)
    return m


def score_injections(inj: pd.DataFrame, flux: pd.DataFrame):
    """(by S/N for every kind, by separation for the blended kinds)."""
    m = _joined(inj, flux)
    by_snr = m.groupby(["band", "kind", "snr_bin"], observed=True).apply(_stats).reset_index()
    by_sep = m[m.kind != "iso"].groupby(["band", "kind", "sep_bin"], observed=True).apply(_stats).reset_index()
    return by_snr, by_sep


def score_colours(inj: pd.DataFrame, flux: pd.DataFrame, colours=COLOURS):
    w = flux.pivot(index="inj_id", columns="band", values="flux")
    t = inj.set_index("inj_id")
    rows = []
    for a, b in colours:
        if a not in w or b not in w:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            err = -2.5 * np.log10((w[a] / w[b]) / (t[f"true_{a}"] / t[f"true_{b}"]).reindex(w.index))
        d = pd.DataFrame({"err": err, "kind": t.kind.reindex(w.index), "snr_bin": pd.cut(t.snr_wide.reindex(w.index), SNR_BINS)})
        g = d.groupby(["kind", "snr_bin"], observed=True).err.agg(
            N="size", bias=lambda v: np.nanmedian(v), scatter=nmad, lost=lambda v: np.mean(~np.isfinite(v))).reset_index()
        g.insert(0, "colour", f"{a}-{b}")
        rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def score_real(src: pd.DataFrame, flux: pd.DataFrame, min_inj_arcsec=5.0, sig_bins=(15, 30, 60, 150, 1e9)):
    m = flux.merge(src, on="src_id", how="inner")
    m = m[m.inj_arcsec >= min_inj_arcsec].copy()
    m["ratio"] = m.flux_wide / m.flux_deep
    m["sig_bin"] = pd.cut(m.sig_deep, sig_bins)
    m["isolated"] = m.nn_arcsec >= 2.0
    return m.groupby(["band", "isolated", "sig_bin"], observed=True).apply(_stats).reset_index()
