"""Euclid DR1 MER catalogue as a reference method for the real-source test.

Steps (each is skipped when its output exists):
  1. download  the per-tile MER final catalogues (`EUC_MER_FINAL-CAT_TILE<id>-...fits`) from the public bucket
               `s3://nasa-irsa-euclid-dr1/dr1/catalogs/MER_FINAL_CATALOG/<tileid>/` (anonymous) for every MER tile
               whose mosaics are in `euclid_dr1/MER/`. Wide tiles (102...) have several catalogue versions over the
               deep field; the one taken is the one whose product XML carries the same PPOID (processing run) as the
               VIS mosaic on disk, i.e. the run our tiles were cut from. The PPOID in the FITS header is checked.
  2. select    the Euclid + DECam columns of every tile into one table per depth
               (`euclid_dr1/catalogs_mer/mer_{deep,wide}_sel.parquet`). Each tile catalogue only holds the objects of
               the tile core, so the union has (almost) no duplicates; the few repeats are dropped.
  3. match     `sources.csv` (positions from the VIS WCS of the deep tile) to each depth, nearest within 0.3".
               -> results/mer_matched.parquet : src_id, ra, dec, and per depth d in {deep, wide} `sep_<d>` (arcsec) and
                  the catalogue columns under their original names with the suffix `_<d>` (fluxes in microJy).
  4. score     -> results/mer_real.csv (src_id, band, flux_wide, flux_deep in tile image units) and
                  results/mer_real_summary.csv (score.score_real).

Total flux used for the scorer: VIS = FLUX_DETECTION_TOTAL (Kron-like total in the detection image; only for
VIS-detected objects, VIS_DET == 1), Y/J/H = FLUX_<band>_TEMPLFIT (template fit, VIS shape convolved to the band).
--flavour sersic or aper2 writes the same tables for FLUX_<band>_SERSIC or FLUX_<band>_2FWHM_APER instead.
Image units: f_img = f_microJy * 10**(0.4 * (zp - 23.9)), zp = 24.5 / 29.8 / 30.1 / 30.0 for VIS / Y / J / H.

Run from `models/`:  python -m photometry.benchmark_dr1.mer_reference [--flavour total]
"""
from __future__ import annotations

import argparse
import glob
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from . import score
from .data import BENCH, MER_BANDS, MER_DIR, S

BUCKET = "nasa-irsa-euclid-dr1"
PREFIX = "dr1/catalogs/MER_FINAL_CATALOG"
MOSAICS = S / "euclid_dr1" / "MER"
CATDIR = S / "euclid_dr1" / "catalogs_mer"
ZP = {"VIS": 24.5, "Y": 29.8, "J": 30.1, "H": 30.0}
RADIUS = 0.3
# columns kept: everything measured in the Euclid bands and DECam, plus flags, classification and shape columns
KEEP = re.compile(r"^(FLUX|FLUXERR|FLAG|SERSIC_FRACT)_(VIS|Y|J|H|NIR_STACK|[UGRIZ]_EXT_DECAM)(_|$)"
                  r"|^FLUX(ERR)?_(SEGMENTATION|DETECTION_TOTAL)$")
DROP_FROM = "AVG_TRANS_WAVE"        # the general columns after the per-band blocks are all kept except these
FLAVOURS = {
    "total": {"VIS": "FLUX_DETECTION_TOTAL", "Y": "FLUX_Y_TEMPLFIT", "J": "FLUX_J_TEMPLFIT", "H": "FLUX_H_TEMPLFIT"},
    "sersic": {b: f"FLUX_{b}_SERSIC" for b in MER_BANDS},
    "aper2": {b: f"FLUX_{b}_2FWHM_APER" for b in MER_BANDS},
}


def mosaic_ppoid(tile: str) -> str:
    f = glob.glob(str(MOSAICS / tile / "VIS" / "EUC_MER_BGSUB-MOSAIC-VIS_*.fits"))
    assert len(f) == 1, f"{tile}: {len(f)} VIS mosaics"
    return fits.getheader(f[0])["PPOID"]


def download(workers=6):
    import s3fs
    fs = s3fs.S3FileSystem(anon=True)
    tiles = sorted(p.name for p in MOSAICS.iterdir() if p.is_dir())

    def one(tile):
        out = CATDIR / tile
        have = list(out.glob("EUC_MER_FINAL-CAT_*.fits"))
        if have:
            return tile, have[0].name, "present"
        ppo = mosaic_ppoid(tile)
        names = fs.ls(f"{BUCKET}/{PREFIX}/{tile}")
        hit = []
        for x in names:
            if x.endswith(".xml"):
                t = fs.cat(x).decode()
                if re.search(r"<PPOId>(.*?)</PPOId>", t).group(1) == ppo:
                    hit += [n for n in re.findall(r"<FileName>(.*?)</FileName>", t) if n.startswith("EUC_MER_FINAL-CAT_")]
        if len(hit) != 1:
            return tile, None, f"{len(hit)} catalogues for PPOID {ppo}"
        name = hit[0].removesuffix(".gz")
        key = f"{BUCKET}/{PREFIX}/{tile}/{name}"
        if key not in names:
            return tile, None, f"{name} not in bucket"
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / (name + ".part")
        fs.get(key, str(tmp))
        assert tmp.stat().st_size == fs.size(key), f"{tile}: short download"
        assert fits.getheader(tmp, 1)["PPOID"] == ppo, f"{tile}: PPOID of the catalogue differs from the mosaic"
        tmp.rename(out / name)
        return tile, name, "downloaded"

    with ThreadPoolExecutor(workers) as ex:
        log = list(ex.map(one, tiles))
    log = pd.DataFrame(log, columns=["tile", "file", "status"])
    log["key"] = [f"{PREFIX}/{t}/{f}" if f else "" for t, f in zip(log.tile, log.file)]
    log.to_csv(CATDIR / "download_log.csv", index=False)
    print(log.status.str.split(" ").str[0].value_counts().to_string())
    bad = log[log.file.isna()]
    if len(bad):
        print(bad.to_string())
    return log


def select(depth: str) -> pd.DataFrame:
    out = CATDIR / f"mer_{depth}_sel.parquet"
    if out.exists():
        return pd.read_parquet(out)
    prefix = {"deep": "101", "wide": "102"}[depth]
    parts = []
    for f in sorted(CATDIR.glob(f"{prefix}*/EUC_MER_FINAL-CAT_*.fits")):
        with fits.open(f, memmap=True) as h:
            d, names = h[1].data, h[1].columns.names
            units = dict(zip(names, h[1].columns.units))
            general = names[names.index("DEBLENDED_FLAG"):]
            cols = names[:8] + [n for n in names if KEEP.search(n)] + general
            assert all(units[n] == "uJy" for n in cols if n.startswith(("FLUX_", "FLUXERR_"))), "flux unit is not uJy"
            parts.append(pd.DataFrame({n: np.asarray(d[n]).astype(d[n].dtype.newbyteorder("=")) for n in cols}))
    t = pd.concat(parts, ignore_index=True)
    empty = [c for c in t if t[c].dtype.kind == "f" and not np.isfinite(t[c]).any()]
    t = t.drop(columns=empty)
    ndup = int(t.OBJECT_ID.duplicated().sum())           # an object on a core boundary can be in two tiles
    assert ndup < 1e-4 * len(t), "many objects repeated between tile catalogues"
    t = t.drop_duplicates("OBJECT_ID").reset_index(drop=True)
    t.to_parquet(out)
    print(f"{depth}: {len(t)} objects, {t.shape[1]} columns kept, {len(empty)} empty columns dropped, "
          f"{ndup} repeated objects dropped")
    return t


def source_radec(src: pd.DataFrame) -> np.ndarray:
    radec = np.zeros((len(src), 2))
    worst = 0.0
    for tile, g in src.groupby("tile"):
        z = np.load(MER_DIR["deep"] / f"{tile}_euclid.npz", allow_pickle=True)
        w = WCS(fits.Header.fromstring(str(z["wcs_VIS"])))
        radec[src.index.get_indexer(g.index)] = np.column_stack(w.all_pix2world(g.x.values, g.y.values, 0))
        c = w.all_pix2world(541.5, 541.5, 0)            # centre of the 1084 px box, 0-based
        worst = max(worst, np.hypot((c[0] - z["ra_center"]) * np.cos(np.radians(c[1])), c[1] - z["dec_center"]) * 3600)
    print(f"tile centre from the WCS vs stored centre: worst {worst:.4f} arcsec")
    assert worst < 0.02
    return radec


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def match(src: pd.DataFrame, radec: np.ndarray, cat: pd.DataFrame, depth: str) -> pd.DataFrame:
    tree = cKDTree(unit(cat.RIGHT_ASCENSION.values, cat.DECLINATION.values))
    chord = 2 * np.sin(np.radians(RADIUS / 3600) / 2)
    dist, j = tree.query(unit(radec[:, 0], radec[:, 1]), distance_upper_bound=chord)
    ok = np.isfinite(dist)
    m = cat.iloc[np.where(ok, j, 0)].reset_index(drop=True)
    for c in m:                                          # nullable integers, so unmatched rows keep the int columns
        if m[c].dtype.kind in "iu":
            m[c] = m[c].astype("Int64")
    m[~ok] = pd.NA
    m.insert(0, "sep", np.where(ok, np.degrees(2 * np.arcsin(np.clip(dist, 0, 2) / 2)) * 3600, np.nan))
    m.index = src.index
    return m.add_suffix(f"_{depth}")


def build_matched() -> pd.DataFrame:
    out = BENCH / "results" / "mer_matched.parquet"
    if out.exists():
        return pd.read_parquet(out)
    src = pd.read_csv(BENCH / "sources.csv")
    radec = source_radec(src)
    t = pd.DataFrame({"src_id": src.src_id, "ra": radec[:, 0], "dec": radec[:, 1]})
    t = pd.concat([t] + [match(src, radec, select(d), d) for d in ("deep", "wide")], axis=1)
    t.to_parquet(out)
    return t


def real_table(m: pd.DataFrame, flavour: str = "total") -> pd.DataFrame:
    rows = []
    for b, col in FLAVOURS[flavour].items():
        k = 10 ** (0.4 * (ZP[b] - 23.9))
        f = {}
        for d in ("wide", "deep"):
            v = m[f"{col}_{d}"].astype(float).to_numpy(copy=True)
            if col == "FLUX_DETECTION_TOTAL":            # the detection total is a VIS flux only for VIS detections
                v[~(m[f"VIS_DET_{d}"] == 1).fillna(False).to_numpy()] = np.nan
            f[d] = v * k
        rows.append(pd.DataFrame({"src_id": m.src_id, "band": b, "flux_wide": f["wide"], "flux_deep": f["deep"]}))
    t = pd.concat(rows, ignore_index=True)
    return t[np.isfinite(t.flux_wide) & np.isfinite(t.flux_deep)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flavour", default="total", choices=list(FLAVOURS))
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    CATDIR.mkdir(parents=True, exist_ok=True)
    if not a.no_download:
        download()
    m = build_matched()
    src = pd.read_csv(BENCH / "sources.csv")
    t = real_table(m, a.flavour)
    name = "mer_real" if a.flavour == "total" else f"mer_{a.flavour}_real"
    t.to_csv(BENCH / "results" / f"{name}.csv", index=False)
    summ = score.score_real(src, t)
    summ.to_csv(BENCH / "results" / f"{name}_summary.csv", index=False)
    print(summ.to_string())


if __name__ == "__main__":
    main()
