"""SIR pipeline vs our two models, object by object, as 1D first-order spectra (detector counts, normalised).

  SIR         : XTRACT 1D (after SIR decontamination), reference dither
  per-source  : scene_test.py joint fit (*_spectra.pt), free spectrum per catalogue source
  cube        : pixel-cube model on foundation features (cube_pilot*.pt), SED summed in a small aperture
                x learned 1st-order throughput x frame sensitivity

All three are divided by their median over 12500-18500 A, so this compares spectral SHAPE only.
"""
import argparse
import glob
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from models.grism.scene import load_frame, sky_catalog, catalog_for_frame  # noqa: E402
from models.grism import cube_data  # noqa: E402
from models.grism.cube import CubeFrame, CubeModel, bspline_basis, ref_pix  # noqa: E402

BASE = REPO / "data/sir_edff"; CALIB = BASE / "calib/dr1_3025"
NOT_USE = 1
WIN = (12500, 18500)


def norm(lam, s, good=None):
    sel = (lam > WIN[0]) & (lam < WIN[1]) & np.isfinite(s)
    if good is not None:
        sel &= good
    return s / np.nanmedian(s[sel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", default=str(REPO / "experiments/grism/cube_pilot_p2cos.pt"))
    ap.add_argument("--persource", default=str(REPO / "experiments/grism/scene_holdout_det23_d3_ssref_spectra.pt"))
    ap.add_argument("--dither", type=int, default=0)
    ap.add_argument("--hmax", type=float, default=21.5)
    ap.add_argument("--nshow", type=int, default=12)
    ap.add_argument("--ap", type=int, default=2, help="aperture half-size on the direct plane [det px]")
    ap.add_argument("--tag", default="_p2cos")
    args = ap.parse_args()

    ck = torch.load(args.cube, map_location="cpu", weights_only=False)
    ca = ck["args"]
    fr = load_frame(BASE, args.dither, "23", CALIB)
    fr["cat"] = catalog_for_frame(fr, sky_catalog(BASE))
    rd, ty0, ty1 = [int(v) for v in ca["rows"].split(",")]
    assert rd == args.dither
    targets = [s for s in fr["cat"] if s["bb1"] is not None and s["bb1"][0, 1] >= ty0 and s["bb1"][1, 1] <= ty1
               and s["bb1"][0, 0] >= 0 and s["bb1"][1, 0] <= 2040]
    mosaic = cube_data.load(ca["mosaic"])
    cf = CubeFrame(fr, "23", mosaic, ck["frames"][args.dither]["rows"], ca["kernel"], device="cpu")
    model = CubeModel(n_feat=mosaic["feat_pca"].shape[0], K=ca["K"], device="cpu")
    model.load_state_dict(ck["model"])
    sens = ck["frames"][args.dither]["sens"].numpy()
    ps = torch.load(args.persource, map_location="cpu", weights_only=False)
    xt = h5py.File(sorted(glob.glob(str(BASE / f"products/3025/xtract/EUC_SIR_W-XTRACT_3025-{args.dither}-DET_23_*.h5")))[-1], "r")
    es = xt["Extracted Spectra"]

    lam = 11900 + 13.4 * np.arange(531)
    with torch.no_grad():
        a = model.coeffs(cf)
        B = torch.tensor(bspline_basis(lam, model.K), dtype=torch.float32)
        thr = model._interp_thr(model.log_thr1, lam).numpy()
    x = (2 * lam - 11900 - 19000) / 7100
    resp = thr * np.exp(sens[0] + sens[1] * x + sens[2] * (2 * x * x - 1))

    rows = []
    for s in targets:
        sid = str(s["id"]); h = s["mags"].get("H", 99.0)
        if h > args.hmax or sid not in es or sid not in ps:
            continue
        g = es[sid]["DET_23"]
        if "DATA/1D/Science" not in g:
            continue
        u = ref_pix(fr["geo"], "23", s["ra"], s["dec"])[0]
        ix = int(round(u[0])) - cf.UX0; iy = int(round(u[1])) - cf.UY0
        p = args.ap
        if not (p <= ix < cf.Wd - p and p <= iy < cf.Hd - p):
            continue
        sl = (slice(iy - p, iy + p + 1), slice(ix - p, ix + p + 1))
        with torch.no_grad():
            f_cube = (torch.einsum("khw,hw->k", a[:, sl[0], sl[1]], cf.vis_nir[sl]) @ B).numpy() * resp
        s_sir = np.array(g["DATA/1D/Science"])[0].astype(float); m_sir = (np.array(g["DATA/1D/Mask"])[0] & NOT_USE) > 0
        lam_sir = float(g["DATA"].attrs["Wlen start"]) + float(g["DATA"].attrs["Wlen inc"]) * np.arange(len(s_sir))
        ncont = len(np.array(g["CONTAMINANTS"])) if "CONTAMINANTS" in g else 0
        f_ps = np.exp(ps[sid]["logf1"].numpy())
        good = ~m_sir & np.isfinite(s_sir)
        if good.sum() < 100 or np.nanmedian(s_sir[good & (lam_sir > WIN[0]) & (lam_sir < WIN[1])]) <= 0 or f_cube.max() <= 0:
            continue
        n_sir = norm(lam_sir, s_sir, good)
        sm = median_filter(np.where(good, n_sir, np.nan), 15, mode="nearest")
        inw = (lam_sir > WIN[0]) & (lam_sir < WIN[1]) & np.isfinite(sm) & (sm > 0.2)
        n_ps = np.interp(lam_sir, lam, norm(lam, f_ps)); n_cu = np.interp(lam_sir, lam, norm(lam, f_cube))
        rms = lambda y: float(np.sqrt(np.nanmedian((y[inw] / sm[inw] - 1) ** 2))) if inw.sum() > 50 else np.nan
        rows.append(dict(id=sid, h=h, type=int(g["Astronomical Object"].attrs["Type"]), ncont=ncont, lam_sir=lam_sir, n_sir=n_sir,
                         bad=m_sir, n_ps=norm(lam, f_ps), n_cu=norm(lam, f_cube), d_ps=rms(n_ps), d_cu=rms(n_cu)))
    rows.sort(key=lambda r: r["h"])
    print(f"{len(rows)} targets with H<{args.hmax} and SIR, per-source and cube spectra")
    for r in rows:
        print(f"{r['id']} H={r['h']:.2f} type={r['type']} ncont={r['ncont']:2d}  |shape - SIR|: per-source {r['d_ps']:.3f} cube {r['d_cu']:.3f}")
    d = np.array([[r["h"], r["d_ps"], r["d_cu"]] for r in rows])
    print("median shape difference from SIR (12500-18500 A): per-source %.3f, cube %.3f" % (np.nanmedian(d[:, 1]), np.nanmedian(d[:, 2])))

    ex = rows[: args.nshow]
    nc = 3; nr = int(np.ceil(len(ex) / nc)) + 1
    fig = plt.figure(figsize=(18, 3.2 * nr))
    for i, r in enumerate(ex):
        ax = fig.add_subplot(nr, nc, i + 1)
        y = np.where(r["bad"], np.nan, r["n_sir"])
        ax.plot(r["lam_sir"], y, color="0.55", lw=0.7, label="SIR 1D")
        ax.plot(lam, r["n_ps"], "C0-", lw=1.2, label="per-source fit")
        ax.plot(lam, r["n_cu"], "C1-", lw=1.6, label="foundation cube")
        ax.set_ylim(0, 2.2); ax.set_xlim(11900, 19000)
        ax.set_title(f"H={r['h']:.1f} {'star' if r['type'] == 1 else 'galaxy'}, {r['ncont']} SIR contaminants", fontsize=9)
        if i == 0:
            ax.legend(fontsize=8)
    ax = fig.add_subplot(nr, 2, 2 * nr - 1)
    ax.scatter(d[:, 0], d[:, 1], s=14, c="C0", label="per-source"); ax.scatter(d[:, 0], d[:, 2], s=14, c="C1", label="foundation cube")
    ax.set_yscale("log"); ax.set_xlabel("H [mag]"); ax.set_ylabel("median |shape / SIR - 1|"); ax.legend(fontsize=8)
    ax = fig.add_subplot(nr, 2, 2 * nr)
    ax.scatter(d[:, 1], d[:, 2], s=14, c=d[:, 0], cmap="viridis"); lim = [0.01, 2]
    ax.plot(lim, lim, "k--", lw=0.8); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("per-source: difference from SIR"); ax.set_ylabel("foundation cube: difference from SIR")
    fig.suptitle("First-order spectra, normalised (detector counts): SIR extraction vs our models, det23 dither 0", y=1.0)
    fig.tight_layout()
    out = REPO / f"experiments/grism/figs/compare_sir_cube{args.tag}.png"
    fig.savefig(out, dpi=90); print("wrote", out)


if __name__ == "__main__":
    main()
