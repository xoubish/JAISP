"""DR1 photometry benchmark: tile loading with real-galaxy injections.

Grids (0-based pixel centres), all fixed to the Rubin tile:
    Rubin   0.2"   512 px     r
    MER     0.1"  1084 px     e = 2 r + 30.5          (VIS and MER-resampled Y/J/H)
    native  0.3"   362 px     n = 180.5 + (r - 255.5) / 1.5     (NISP Y/J/H at its own sampling)
A stamp box is 63 Rubin px (12.6") with origin r0 = 1 mod 3 on both axes, so it is a whole number of
pixels in all three grids (126 MER px from 2 r0 + 30, 42 native px from 11 + 2 (r0 - 1) / 3). Pasting a
stamp at another origin of the same kind keeps the registration between the bands exact, with no resampling.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

S = Path(os.environ.get("JAISP_STAGE", "/stage/irsa-jointproc-data00/JAISP"))
BENCH = Path(os.environ.get("JAISP_PHOT_BENCH", S / "photometry_benchmark_dr1"))
RUBIN_DIR = S / "rubin_tiles_edfs_b_dp2"
MER_DIR = {d: S / f"euclid_tiles_edfs_b_dr1_{d}_rubingrid" for d in ("deep", "wide")}
NAT_DIR = {d: S / f"euclid_tiles_edfs_b_dr1_nisp03_rubingrid_{d}" for d in ("deep", "wide")}

RUBIN_BANDS = ("u", "g", "r", "i", "z", "y")
MER_BANDS = ("VIS", "Y", "J", "H")
NAT_BANDS = ("Y", "J", "H")
# keys used in the truth table and by the scorer: Rubin, MER-grid Euclid, native-grid NISP
BAND_KEYS = RUBIN_BANDS + MER_BANDS + tuple(b + "n" for b in NAT_BANDS)
NR, NE, NN = 63, 126, 42            # stamp box size in Rubin / MER / native pixels
SCALE = {"rubin": 0.2, "mer": 0.1, "nat": 0.3}


def box_slices(r0x: int, r0y: int):
    """Slices of one stamp box in the Rubin, MER and native arrays."""
    assert r0x % 3 == 1 and r0y % 3 == 1, "box origin must be 1 mod 3"
    sl = lambda a, n: slice(a, a + n)
    ex, ey = 2 * r0x + 30, 2 * r0y + 30
    nx, ny = 11 + 2 * (r0x - 1) // 3, 11 + 2 * (r0y - 1) // 3
    return ((sl(r0y, NR), sl(r0x, NR)), (sl(ey, NE), sl(ex, NE)), (sl(ny, NN), sl(nx, NN)))


def mer_to_rubin(e):
    return (np.asarray(e, float) - 30.5) / 2.0


def rubin_to_native(r):
    return 180.5 + (np.asarray(r, float) - 255.5) / 1.5


def box_origin_for(x_mer: float, y_mer: float):
    """Box origin (1 mod 3) whose centre is nearest to a source at MER pixel (x, y)."""
    out = []
    for v in (x_mer, y_mer):
        r = mer_to_rubin(v) - (NR - 1) / 2.0
        out.append(int(3 * np.round((r - 1) / 3.0) + 1))
    return out[0], out[1]


def load_raw(tile: str, depth: str):
    """One tile at the given Euclid depth ('deep' or 'wide'); Rubin has a single depth."""
    r = np.load(RUBIN_DIR / f"{tile}.npz", allow_pickle=True)
    e = np.load(MER_DIR[depth] / f"{tile}_euclid.npz", allow_pickle=True)
    n = np.load(NAT_DIR[depth] / f"{tile}_nisp.npz", allow_pickle=True)
    return {
        "tile": tile, "depth": depth,
        "rubin_img": r["img"].astype(np.float32), "rubin_var": r["var"].astype(np.float32), "rubin_mask": r["mask"],
        "mer_img": {b: e[f"img_{b}"].astype(np.float32) for b in MER_BANDS},
        "mer_var": {b: e[f"var_{b}"].astype(np.float32) for b in MER_BANDS},
        "mer_zp": {b: float(e[f"magzero_{b}"]) for b in MER_BANDS},
        "nat_img": {b: n[f"img_{b}"].astype(np.float32) for b in NAT_BANDS},
        "nat_var": {b: n[f"var_{b}"].astype(np.float32) for b in NAT_BANDS},
    }


class Benchmark:
    """Injection catalogue, donor stamps and the real-source sample of the benchmark."""

    def __init__(self, root: Path | str = BENCH):
        self.root = Path(root)
        self.inj = pd.read_csv(self.root / "injections.csv")
        self.donors = pd.read_csv(self.root / "donors.csv")
        self.src = pd.read_csv(self.root / "sources.csv") if (self.root / "sources.csv").exists() else None
        mm = lambda name: np.load(self.root / name, mmap_mode="r")
        self.st_rubin, self.st_mer, self.st_nat = mm("donors_rubin.npy"), mm("donors_mer.npy"), mm("donors_nat.npy")
        self.tiles = sorted(self.inj.tile.unique())
        self._by_tile = {t: g for t, g in self.inj.groupby("tile")}

    def injections(self, tile: str) -> pd.DataFrame:
        return self._by_tile.get(tile, self.inj.iloc[:0])

    def load(self, tile: str, depth: str = "wide", inject: bool = True):
        """Tile arrays with the benchmark injections added (the same stamps at either depth)."""
        d = load_raw(tile, depth)
        if not inject:
            return d
        for row in self.injections(tile).itertuples():
            sr, se, sn = box_slices(row.r0x, row.r0y)
            k, f = int(row.donor), np.float32(row.scale)
            d["rubin_img"][(slice(None),) + sr] += f * self.st_rubin[k]
            for j, b in enumerate(MER_BANDS):
                d["mer_img"][b][se] += f * self.st_mer[k, j]
            for j, b in enumerate(NAT_BANDS):
                d["nat_img"][b][sn] += f * self.st_nat[k, j]
        return d
