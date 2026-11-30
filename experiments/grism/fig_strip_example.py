"""Diagnose the held-out strip frame: phantom sources (model but no data) and flux ratios of bright traces."""
import sys, numpy as np, torch
from pathlib import Path
REPO = Path("/home/shemmati/Work/Projects/JAISP"); sys.path.insert(0, str(REPO))
from models.grism.scene import GrismScene, TileStamps, load_frame, sky_catalog, catalog_for_frame
from models.grism.mer_mosaic import MerMosaicStamps, StampUnion, mer_sky_catalog
from models.grism.mer_psf import MerPsf, tile_for
from collections import Counter
BASE = REPO / "data/sir_edff"; CALIB = BASE / "calib/dr1_3025"
dithers = [(0, "34"), (1, "34"), (2, "34"), (3, "34"), (30300, "31"), (30301, "31"), (30302, "31"), (30303, "31")]
frames = [load_frame(BASE, k, d, CALIB) for k, d in dithers]
sky = sky_catalog(BASE); sky = sky + mer_sky_catalog("/tmp/shemmati_grism/products/mer", exclude=sky)
for fr in frames: fr["cat"] = catalog_for_frame(fr, sky)
def partial(s, frac=0.5):
    if s["bb1"] is None: return False
    lo, hi = s["bb1"][0], s["bb1"][1]
    return (min(hi[0], 2040) - max(lo[0], 0)) >= frac * max(hi[0] - lo[0], 1) and lo[1] >= 0 and hi[1] <= 2040
cnt = {}
for fr in frames: cnt.setdefault(fr["obs"], Counter()).update({s["id"] for s in fr["cat"] if partial(s)})
common = set.intersection(*[{i for i, n in c.items() if n >= 2} for c in cnt.values()])
allcat = {}
for fr in frames:
    for s in fr["cat"]: allcat.setdefault(s["id"], s)
targets = {i: allcat[i] for i in common}
tiles = StampUnion(TileStamps(str(REPO / "data/euclid_tiles_all/tile_*_euclid.npz")), MerMosaicStamps("/tmp/shemmati_grism/products/mer"))
root = BASE / "products/mer_psf"; tc = (np.mean([s["ra"] for s in targets.values()]), np.mean([s["dec"] for s in targets.values()]))
scene = GrismScene(frames, "34", (0, 0), (2040, 2040), tiles, kernel_npz=str(REPO / "experiments/grism/nisps_kernel_fit_kfit2.npz"), device="cpu", lam_step=13.4, targets=targets, star_psf=MerPsf(root, tile_for(root, *tc), "VIS", "GRID"))
sp = torch.load(REPO / "experiments/grism/scene_holdout_det34_d30303_strip2_spectra.pt")
scene.init_params(spec_step=1)
for sid, s in scene.sources.items():
    if sid in sp:
        with torch.no_grad(): s.logf1.copy_(sp[sid]["logf1"]); s.logf0.copy_(sp[sid]["logf0"]); s.shift.copy_(sp[sid]["shift"])
fp = sp["_frames"]
for fr in frames:
    for k, v in fp.get(fr["dither"], {}).items():
        if k in fr and torch.is_tensor(fr[k]):
            with torch.no_grad(): fr[k].copy_(v)
# ---- reader figure: prediction of an UNSEEN observation (3030, dither 3) for the brightest common targets ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fr = frames[-1]; d = fr["dat"].numpy(); w = fr["w"].numpy(); good = w > 0; noise = np.sqrt(1 / np.maximum(w, 1e-12))
with torch.no_grad():
    full = scene.render_frame(fr, with_bkg=False).numpy()
bkg = np.median((d - full)[good & (full < noise)])
lam = scene.lam
cands = []
for sid in targets:
    s = scene.sources.get(sid); tr = s.traces.get((fr["dither"], 1)) if s else None
    if tr is None: continue
    xs = tr.centre_px[0] + tr.shift_px[:, 0]; ys = tr.centre_px[1] + tr.shift_px[:, 1]
    on = (xs > 5) & (xs < 2035) & (ys > 8) & (ys < 2032)
    if on.mean() < 0.6: continue
    cands.append((s.hmag, sid))
cands.sort(); picks = [sid for _, sid in cands[:5]]
fig = plt.figure(figsize=(15, 3.2 * len(picks)))
gs = fig.add_gridspec(len(picks), 3, width_ratios=[2.2, 2.2, 1.6], hspace=0.5, wspace=0.25)
for k, sid in enumerate(picks):
    s = scene.sources[sid]; tr = s.traces[(fr["dither"], 1)]
    xs = tr.centre_px[0] + tr.shift_px[:, 0]; ys = tr.centre_px[1] + tr.shift_px[:, 1]
    with torch.no_grad():
        own = scene.render_frame(fr, with_bkg=False, only={sid}, orders=(1,)).numpy()
    others = full - own
    x0 = int(max(np.floor(xs.min()) - 5, 0)); x1 = int(min(np.ceil(xs.max()) + 5, 2040)); yc = int(round(np.median(ys))); y0, y1 = max(yc - 8, 0), min(yc + 9, 2040)
    sl = (slice(y0, y1), slice(x0, x1)); D = d[sl] - bkg; M = full[sl]
    sig = np.median(noise[sl]); st = lambda im: np.arcsinh(im / (3 * sig)); vmax = st(np.percentile(D, 99.5))
    for j, (im, title) in enumerate(((D, "data: observation 3030, dither 3 (never fitted)"), (M, "prediction from obs 3025 + the other 3030 dithers"))):
        ax = fig.add_subplot(gs[k, j]); ax.imshow(st(im), origin="lower", cmap="gray", vmin=-1, vmax=vmax, aspect="auto", extent=[x0, x1, y0, y1])
        ax.set_yticks([]); ax.set_title(title if k == 0 else "", fontsize=10)
        if j == 0: ax.set_ylabel(f"{sid}\nH={s.hmag:.1f}", fontsize=8)
        for lm in (13000, 15000, 17000):
            i = int(np.argmin(np.abs(lam - lm))); ax.axvline(xs[i], color="y", lw=0.4, alpha=0.6)
    def boxcar(img):
        out = np.full(len(lam), np.nan)
        for i in range(len(lam)):
            x = int(round(xs[i])); y = int(round(ys[i]))
            if 0 <= x < 2040 and 3 <= y < 2037:
                col = img[y - 3:y + 4, x]; ww = w[y - 3:y + 4, x]
                out[i] = col[ww > 0].sum() if (ww > 0).sum() >= 5 else np.nan
        return out
    sm = lambda a: np.convolve(np.nan_to_num(a), np.ones(5) / 5, mode="same")
    raw1d = sm(boxcar(d - bkg)); clean1d = sm(boxcar(d - bkg - others)); mod1d = sm(boxcar(own))
    ax = fig.add_subplot(gs[k, 2]); n = np.nanmedian(mod1d[(lam > 13000) & (lam < 18000)]) or 1.0
    ax.plot(lam, raw1d / n, color="0.6", lw=0.8, label="data, raw boxcar")
    ax.plot(lam, clean1d / n, color="k", lw=0.9, label="data minus predicted contaminants")
    ax.plot(lam, mod1d / n, color="tab:blue", lw=1.1, label="predicted target")
    ax.set_ylim(-0.5, 2.5); ax.set_xlim(lam[0], lam[-1]); ax.grid(alpha=0.3); ax.set_xlabel("wavelength [A]" if k == len(picks) - 1 else "")
    if k == 0: ax.legend(fontsize=7, loc="upper right")
fig.suptitle("Cross-observation test: spectra fitted on 3025 (DET34) + three 3030 dithers predict the unseen fourth 3030 dither (DET31)", fontsize=11)
out = REPO / "experiments/grism/fig_strip_crossobs_strip2.png"; fig.savefig(out, dpi=100, bbox_inches="tight"); print("wrote", out)
