"""Collect per-tile outputs of run_mixture / run_tractor into the benchmark result files and score them.

    python -m photometry.benchmark_dr1.collect --method mixture --work work_mixture --mode image
    python -m photometry.benchmark_dr1.collect --method mixture_pop --work work_mixture --mode population
    python -m photometry.benchmark_dr1.collect --method tractor --work work_tractor
-> results/<method>_{inj,real}.csv and results/<method>_{by_snr,by_sep,colours,real_summary}.csv
`--tiles a b` restricts to Benchmark().tiles[a:b]; `--work` takes one or more folders (absolute paths allowed).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import score
from .data import BENCH, Benchmark


def load(works, depth: str, tiles, mode=None):
    frames = []
    for t in tiles:
        for work in works:
            p = work / depth / f"{t}.csv"
            if p.exists() and p.stat().st_size > 5:
                frames.append(pd.read_csv(p, low_memory=False))
    if not frames:
        return pd.DataFrame(columns=["tile", "depth", "is_inj", "id", "band", "flux", "flux_err"]), 0
    n_tiles = len({f.tile.iloc[0] for f in frames if len(f)})
    d = pd.concat(frames, ignore_index=True)
    if "failure" in d:
        d = d[d.failure.isna() | (d.failure == "")]
    if mode is not None and "mode" in d:
        d = d[d["mode"] == mode]
    return d.drop_duplicates(["is_inj", "id", "band"] + (["mode"] if "mode" in d else [])), n_tiles


def collect(method, work, mode=None, tiles=None, out=None, bench=BENCH):
    B = Benchmark(bench)
    tiles = B.tiles if tiles is None else tiles
    out = Path(out) if out else B.root / "results"
    out.mkdir(parents=True, exist_ok=True)
    wide, nw = load(work, "wide", tiles, mode)
    deep, nd = load(work, "deep", tiles, mode)
    inj = wide[wide.is_inj.astype(bool)][["id", "band", "flux", "flux_err"]].rename(columns={"id": "inj_id"})
    inj.to_csv(out / f"{method}_inj.csv", index=False)
    by_snr, by_sep = score.score_injections(B.inj, inj)
    by_snr.to_csv(out / f"{method}_by_snr.csv", index=False)
    by_sep.to_csv(out / f"{method}_by_sep.csv", index=False)
    score.score_colours(B.inj, inj).to_csv(out / f"{method}_colours.csv", index=False)
    n_real = 0
    if len(deep):
        w = wide[~wide.is_inj.astype(bool)][["id", "band", "flux"]].rename(columns={"id": "src_id", "flux": "flux_wide"})
        d = deep[~deep.is_inj.astype(bool)][["id", "band", "flux"]].rename(columns={"id": "src_id", "flux": "flux_deep"})
        real = w.merge(d, on=["src_id", "band"], how="inner")
        real = real[real.src_id.isin(B.src.src_id[B.src.sig_deep >= 15])]
        real.to_csv(out / f"{method}_real.csv", index=False)
        score.score_real(B.src, real).to_csv(out / f"{method}_real_summary.csv", index=False)
        n_real = real.src_id.nunique()
    expected = B.inj.tile.isin(tiles).sum()
    print(f"{method}: tiles wide {nw} / deep {nd} of {len(tiles)}; injections measured {inj.inj_id.nunique()} of {expected}; real sources {n_real} -> {out}")
    return by_snr, by_sep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True)
    ap.add_argument("--work", required=True, nargs="+", help="one or more work folders (relative to the benchmark root or absolute)")
    ap.add_argument("--mode", default=None, help="mixture prior mode to keep (image, population, foundation)")
    ap.add_argument("--tiles", type=int, nargs=2, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    B = Benchmark()
    work = [Path(w) if Path(w).is_absolute() else B.root / w for w in a.work]
    collect(a.method, work, a.mode, None if a.tiles is None else B.tiles[a.tiles[0]:a.tiles[1]], a.out)


if __name__ == "__main__":
    main()
