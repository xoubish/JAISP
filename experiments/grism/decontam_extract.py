"""Decontaminate and extract first-order spectra with the pixel-cube model, and test it against SIR.

For every target and every dither of det23:
  contaminants C = cube rendering of everything EXCEPT a small disc around the target on the direct plane
  target profile T = cube rendering of the disc alone
  1D spectrum     = profile-weighted (Horne) extraction along the trace of
                      raw   : data - background
                      decon : data - background - C
SIR's own decontaminated 1D spectrum of the same dither comes from the XTRACT product.

No truth is available, so the test is internal consistency: contaminants fall on different parts of the
trace in different dithers (RGS000 / RGS180, tilts), hence a correctly decontaminated spectrum must agree
between dithers. We measure |s_A - s_B| (each normalised to its median) in 134 A bins, separately for bins
the cube calls contaminated and clean, for raw / cube-decontaminated / SIR.
"""
import argparse
import glob
import itertools
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from models.grism.scene import load_frame, sky_catalog, catalog_for_frame  # noqa: E402
from models.grism import cube_data  # noqa: E402
from models.grism.cube import CubeFrame, CubeModel, ref_pix, deltas, fourier_shift  # noqa: E402

BASE = REPO / "data/sir_edff"; CALIB = BASE / "calib/dr1_3025"
LAM = 11900 + 13.4 * np.arange(531)
NB = 10                                   # bin: 10 samples = 134 A
WIN = (12300, 18700)


def binned(y, ok):
    n = len(y) // NB
    y = np.where(ok, y, np.nan)[: n * NB].reshape(n, NB)
    good = np.isfinite(y).sum(1) >= NB * 0.7
    with np.errstate(all="ignore"):
        return np.where(good, np.nanmean(y, 1), np.nan)


def extract(P, R, w):
    """P, R, w: (rows, cols) -> counts per column, sigma, usable flag."""
    den = (P * P * w).sum(0); tot = P.sum(0)
    cov = (P * (w > 0)).sum(0) / np.maximum(tot, 1e-30)
    ok = (den > 0) & (cov > 0.6) & (tot > 0)
    f = (P * R * w).sum(0) / np.maximum(den, 1e-30)
    return f * tot, tot / np.sqrt(np.maximum(den, 1e-30)), ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", default=str(REPO / "experiments/grism/cube_pilot_p2cos.pt"))
    ap.add_argument("--hmax", type=float, default=22.0)
    ap.add_argument("--radius", type=float, default=12.0, help="maximum target radius on the direct plane [det px]")
    ap.add_argument("--half", type=int, default=6, help="extraction half-height [det px]")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", default="_p2cos")
    args = ap.parse_args()
    dev = args.device
    ck = torch.load(args.cube, map_location="cpu", weights_only=False)
    ca = ck["args"]
    frames = [load_frame(BASE, d, "23", CALIB) for d in range(4)]
    skycat = sky_catalog(BASE)
    for fr in frames:
        fr["cat"] = catalog_for_frame(fr, skycat)
    rd, ty0, ty1 = [int(v) for v in ca["rows"].split(",")]
    targets = [s for s in frames[rd]["cat"] if s["bb1"] is not None and s["bb1"][0, 1] >= ty0 and s["bb1"][1, 1] <= ty1
               and s["bb1"][0, 0] >= 0 and s["bb1"][1, 0] <= 2040 and s["mags"].get("H", 99.0) < args.hmax]
    print(f"{len(targets)} targets with H<{args.hmax}", flush=True)
    mosaic = cube_data.load(ca["mosaic"])
    model = CubeModel(n_feat=mosaic["feat_pca"].shape[0], K=ca["K"], device=dev)
    model.load_state_dict(ck["model"]); model.eval()

    res = {str(s["id"]): dict(h=s["mags"].get("H", 99.0), d={}) for s in targets}
    cut = {}
    for fr in frames:
        d = fr["dither"]
        cf = CubeFrame(fr, "23", mosaic, ck["frames"][d]["rows"], ca["kernel"], device=dev)
        with torch.no_grad():
            for k in ("sens", "bkg", "dxy"):
                getattr(cf, k).copy_(ck["frames"][d][k].to(dev))
            a = model.coeffs(cf)
            v1, v0 = model.kernel_values(cf)
            shift = bool((cf.dxy != 0).any())
            rend = lambda aa: (fourier_shift(cf.disperse(cf.Vg, aa, v1, v0), cf.dxy) if shift else cf.disperse(cf.Vg, aa, v1, v0))
            S = rend(a).cpu().numpy()                                    # all sources, no background
            bkg = (cf.bkg[0] + cf.bkg[1] * cf.xx + cf.bkg[2] * cf.yy).cpu().numpy()
            dat = cf.dat.cpu().numpy() - bkg; w = cf.w.cpu().numpy()
            yy, xx = torch.meshgrid(torch.arange(cf.Hd, device=dev), torch.arange(cf.Wd, device=dev), indexing="ij")
            xf = sorted(glob.glob(str(BASE / f"products/3025/xtract/EUC_SIR_W-XTRACT_3025-{d}-DET_23_*.h5")))
            es = h5py.File(xf[-1], "r")["Extracted Spectra"] if xf else {}      # the DR1 bundle has no det23 XTRACT for dither 1
            dxy = cf.dxy.cpu().numpy()
            cpos = ref_pix(fr["geo"], "23", np.array([c["ra"] for c in fr["cat"]]), np.array([c["dec"] for c in fr["cat"]])) - np.array([cf.UX0, cf.UY0])
            cid = np.array([str(c["id"]) for c in fr["cat"]])
            n_ok = 0
            for s in targets:
                sid = str(s["id"])
                u = ref_pix(fr["geo"], "23", s["ra"], s["dec"])[0]
                tr = u[None] + deltas(fr["geo"], "23", s["ra"], s["dec"], LAM, 1)[0] + dxy[None]
                ux, uy = u[0] - cf.UX0, u[1] - cf.UY0
                if not (0 <= ux < cf.Wd and 0 <= uy < cf.Hd):
                    continue
                xs = tr[:, 0]; ys = tr[:, 1] - cf.r0
                c0, c1 = int(np.floor(xs.min())), int(np.ceil(xs.max())) + 1
                if c0 < 0 or c1 > 2040:
                    continue
                # follow the trace (tilted by up to 4 deg): rows centred on the trace in every column
                o = np.argsort(xs)
                cc = np.arange(c0, c1)
                yc = np.rint(np.interp(cc, xs[o], ys[o])).astype(int)
                rr = yc[None, :] + np.arange(-args.half, args.half + 1)[:, None]
                inside = (rr >= 0) & (rr < S.shape[0])
                if inside.all(0).mean() < 0.5:
                    continue
                rr = np.clip(rr, 0, S.shape[0] - 1); ci = np.broadcast_to(cc[None, :], rr.shape)
                # target region on the direct plane: pixels within `radius` that are closer to the target than to
                # any other catalogue source (so an extended target keeps its own outskirts)
                R = int(np.ceil(args.radius)); ix, iy = int(round(ux)), int(round(uy))
                x0w, x1w, y0w, y1w = max(ix - R, 0), min(ix + R + 1, cf.Wd), max(iy - R, 0), min(iy + R + 1, cf.Hd)
                gy, gx = np.mgrid[y0w:y1w, x0w:x1w]
                dt = (gx - ux) ** 2 + (gy - uy) ** 2
                near = (np.abs(cpos[:, 0] - ux) < 2 * R + 1) & (np.abs(cpos[:, 1] - uy) < 2 * R + 1) & (cid != sid)
                do = np.min([(gx - px) ** 2 + (gy - py) ** 2 for px, py in cpos[near]], 0) if near.any() else np.full(dt.shape, np.inf)
                disc = torch.zeros(cf.Hd, cf.Wd, device=dev)
                disc[y0w:y1w, x0w:x1w] = torch.tensor(((dt <= args.radius ** 2) & (dt <= do)).astype(np.float32), device=dev)
                T = rend(a * disc[None]).cpu().numpy()[rr, ci]
                C = S[rr, ci] - T
                D = dat[rr, ci]; W = w[rr, ci] * inside
                raw, sig, ok = extract(T, D, W)
                dec, _, _ = extract(T, D - C, W)
                con, _, _ = extract(T, C, W)
                mod = T.sum(0)
                cols = cc + 0.0
                lam_col = np.interp(cols, xs[o], LAM[o])
                oc = np.argsort(lam_col)
                rs = lambda y: np.interp(LAM, lam_col[oc], y[oc])
                e = dict(raw=rs(raw), dec=rs(dec), con=rs(con), mod=rs(mod), sig=rs(sig), ok=rs(ok.astype(float)) > 0.99)
                if sid in es and "DET_23" in es[sid] and "DATA/1D/Science" in es[sid]["DET_23"]:
                    g = es[sid]["DET_23"]
                    ss = np.array(g["DATA/1D/Science"])[0].astype(float); ms = (np.array(g["DATA/1D/Mask"])[0] & 1) > 0
                    ls = float(g["DATA"].attrs["Wlen start"]) + float(g["DATA"].attrs["Wlen inc"]) * np.arange(len(ss))
                    e["sir"] = np.interp(LAM, ls, np.where(np.isfinite(ss), ss, 0.0))
                    e["sir_ok"] = (np.interp(LAM, ls, (ms | ~np.isfinite(ss)).astype(float)) < 0.01)
                res[sid]["d"][d] = e
                cut[(sid, d)] = dict(D=D, C=C, T=T, W=W, c0=c0)
                n_ok += 1
        print(f"dither {d} {fr['grism']}_{fr['tilt']}: {n_ok} targets extracted", flush=True)
        del cf
        if dev == "cuda":
            torch.cuda.empty_cache()

    # ---------------- consistency between dithers
    inwin = binned(((LAM > WIN[0]) & (LAM < WIN[1])).astype(float), np.ones(len(LAM), bool)) > 0.99
    rec = []      # per (target, pair, bin): h, contamination fraction, |diff| raw, dec, sir
    for sid, r in res.items():
        b = {}
        for d, e in r["d"].items():
            m = binned(e["mod"], e["ok"])
            sc = np.nanmedian(m[inwin]) if np.isfinite(m[inwin]).sum() > 10 else np.nan
            if not np.isfinite(sc) or sc <= 0:
                continue
            x = dict(cf=binned(e["con"], e["ok"]) / np.maximum(m, 0.05 * sc), snr=binned(e["mod"] / e["sig"], e["ok"]) * np.sqrt(NB))
            for k in ("raw", "dec"):
                y = binned(e[k], e["ok"])
                # scale by the model (continuum) level of this frame: removes frame sensitivity, not contamination
                x[k] = y / sc
            if "sir" in e:
                y = binned(e["sir"], e["sir_ok"] & e["ok"])
                x["sir"] = y
            b[d] = x
        # SIR counts are in other units: one scale per target (all dithers) to the cube-decontaminated level
        num = [np.nanmedian(x["sir"][inwin]) for x in b.values() if "sir" in x]
        den = [np.nanmedian(x["dec"][inwin]) for x in b.values() if "sir" in x]
        if num and np.isfinite(np.nanmedian(num)) and np.nanmedian(num) > 0:
            k = np.nanmedian(den) / np.nanmedian(num)
            for x in b.values():
                if "sir" in x:
                    x["sir"] = x["sir"] * k
        r["b"] = b
        for da, db in itertools.combinations(sorted(b), 2):
            A, B = b[da], b[db]
            if "sir" not in A or "sir" not in B:
                continue
            good = inwin & np.isfinite(A["raw"]) & np.isfinite(B["raw"]) & np.isfinite(A["sir"]) & np.isfinite(B["sir"])
            lvl = 0.5 * (A["dec"] + B["dec"])
            for i in np.where(good)[0]:
                rec.append((r["h"], max(A["cf"][i], B["cf"][i]), abs(A["raw"][i] - B["raw"][i]), abs(A["dec"][i] - B["dec"][i]),
                            abs(A["sir"][i] - B["sir"][i]), min(A["snr"][i], B["snr"][i]), frames[da]["grism"] != frames[db]["grism"]))
    rec = np.array(rec, float)
    print(f"{len(rec)} (target, dither pair, 134 A bin) samples valid in all three methods")
    out = {}
    for name, sel in (("contaminated (>30% of target)", rec[:, 1] > 0.3), ("mild (5-30%)", (rec[:, 1] > 0.05) & (rec[:, 1] <= 0.3)),
                      ("clean (<5%)", rec[:, 1] <= 0.05)):
        for sn_name, sn in (("S/N>5 per bin", rec[:, 5] > 5), ("all", np.ones(len(rec), bool))):
            m = sel & sn
            if m.sum() < 20:
                continue
            v = [np.median(rec[m, 2]), np.median(rec[m, 3]), np.median(rec[m, 4])]
            out[(name, sn_name)] = v
            print(f"{name:32s} {sn_name:14s} n={m.sum():5d}  median |A-B|/level: raw {v[0]:.3f}  cube-decon {v[1]:.3f}  SIR {v[2]:.3f}")
    np.savez_compressed(REPO / f"experiments/grism/decontam_extract{args.tag}.npz", rec=rec)

    # ---------------- figures
    fdir = REPO / "experiments/grism/figs"
    lam_b = LAM[: len(LAM) // NB * NB].reshape(-1, NB).mean(1)
    # (1) summary
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    hi = rec[:, 5] > 5
    for ax, (name, sel) in zip(axes[:2], (("contaminated bins (>30% of the target)", rec[:, 1] > 0.3), ("clean bins (<5%)", rec[:, 1] <= 0.05))):
        m = sel & hi
        for j, (lab, c) in enumerate((("no decontamination", "C3"), ("foundation cube", "C1"), ("SIR", "0.3"))):
            v = np.sort(rec[m, 2 + j])
            ax.plot(v, np.linspace(0, 1, len(v)), color=c, lw=1.8, label=f"{lab}: median {np.median(v):.3f}")
        ax.set_xscale("log"); ax.set_xlim(3e-3, 5); ax.set_xlabel("|spectrum in dither A - dither B| / continuum level")
        ax.set_ylabel("cumulative fraction of bins"); ax.set_title(f"{name}, S/N>5  (n={m.sum()})", fontsize=10); ax.legend(fontsize=8, loc="upper left")
    ax = axes[2]
    edges = np.array([0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 5])
    for j, (lab, c) in enumerate((("no decontamination", "C3"), ("foundation cube", "C1"), ("SIR", "0.3"))):
        ys = [np.median(rec[hi & (rec[:, 1] > a) & (rec[:, 1] <= b_), 2 + j]) if (hi & (rec[:, 1] > a) & (rec[:, 1] <= b_)).sum() > 15 else np.nan
              for a, b_ in zip(edges[:-1], edges[1:])]
        ax.plot(np.arange(len(ys)), ys, "o-", color=c, label=lab)
    ax.set_xticks(np.arange(len(edges) - 1)); ax.set_xticklabels([f"{a:g}-{b_:g}" for a, b_ in zip(edges[:-1], edges[1:])], fontsize=8)
    ax.set_yscale("log"); ax.set_xlabel("contaminant / target flux in the bin (cube prediction)"); ax.set_ylabel("median dither-to-dither mismatch")
    ax.legend(fontsize=8); ax.set_title("mismatch vs contamination level, S/N>5", fontsize=10)
    fig.suptitle("Does decontamination make the same object's spectrum agree between dithers? (det23, obs 3025)")
    fig.tight_layout(); fig.savefig(fdir / f"decontam_consistency{args.tag}.png", dpi=95)

    # (2) examples: most contaminated bright targets, two dithers each
    cand = []
    for sid, r in res.items():
        b = r.get("b", {})
        ds = [d for d in b if "sir" in b[d]]
        if len(ds) < 2:
            continue
        best = max(itertools.combinations(sorted(ds), 2),
                   key=lambda p: np.nanmean(np.maximum(b[p[0]]["cf"], b[p[1]]["cf"])[inwin] > 0.3))
        frac = np.nanmean(np.maximum(b[best[0]]["cf"], b[best[1]]["cf"])[inwin] > 0.3)
        snr = np.nanmedian(b[best[0]]["snr"][inwin])
        if frac > 0.1 and snr > 4:
            cand.append((r["h"], sid, best, frac))
    cand.sort()
    ex = cand[:6]
    if ex:
        fig, axes = plt.subplots(len(ex), 3, figsize=(18, 2.9 * len(ex)), squeeze=False)
        for row, (h, sid, (da, db), frac) in zip(axes, ex):
            b = res[sid]["b"]
            for ax, k, title in zip(row, ("raw", "dec", "sir"), ("no decontamination", "foundation cube decontaminated", "SIR decontaminated")):
                for d, c in ((da, "C0"), (db, "C3")):
                    ax.plot(lam_b, b[d][k], color=c, lw=1.3, label=f"dither {d} ({frames[d]['grism']}_{frames[d]['tilt']})")
                    ax.fill_between(lam_b, 0, 1, where=np.nan_to_num(b[d]["cf"]) > 0.3, color=c, alpha=0.10, transform=ax.get_xaxis_transform(), lw=0)
                med = np.nanmedian(b[da]["dec"][inwin])
                ax.set_ylim(-0.3 * med, 3.0 * med); ax.set_xlim(*WIN); ax.axhline(0, color="k", lw=0.4)
                dd = np.abs(b[da][k] - b[db][k])[inwin]
                ax.set_title(f"{title}: H={h:.1f}, median mismatch {np.nanmedian(dd) / med:.2f}", fontsize=9)
            row[0].legend(fontsize=7)
        axes[-1, 1].set_xlabel("lambda [A]   (shaded: cube predicts contamination > 30% of the target in that dither)")
        fig.tight_layout(); fig.savefig(fdir / f"decontam_examples{args.tag}.png", dpi=90)
        # (3) 2D view of the first example
        h, sid, (da, db), frac = ex[0]
        fig, axes = plt.subplots(6, 1, figsize=(18, 8))
        for i, d in enumerate((da, db)):
            c = cut[(sid, d)]
            v = np.nanpercentile(c["D"], 99.5)
            for ax, img, lab in zip(axes[3 * i: 3 * i + 3], (c["D"], c["C"], c["D"] - c["C"]),
                                    ("data - background", "cube contaminant model", "decontaminated")):
                cm = plt.get_cmap("gray").copy(); cm.set_bad("#7a2a2a")
                ax.imshow(np.where(c["W"] > 0, img, np.nan), origin="lower", aspect="auto", cmap=cm, vmin=-0.1 * v, vmax=v, interpolation="nearest")
                ax.set_ylabel(f"dither {d}\n{lab}", fontsize=8); ax.set_xticks([])
        fig.suptitle(f"2D trace cut-outs of the H={h:.1f} example (rows follow the trace; dark red = masked pixels)")
        fig.tight_layout(); fig.savefig(fdir / f"decontam_2d{args.tag}.png", dpi=90)
    print("wrote figures in", fdir)


if __name__ == "__main__":
    main()
