"""Check the pixel-cube disperser against the validated per-source renderer (one isolated galaxy, 1st order)."""
import sys, time
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from models.grism.scene import load_frame, sky_catalog, catalog_for_frame
from models.grism import cube_data
from models.grism.cube import CubeFrame, bspline_basis
from models.grism.renderer import SourceTrace, render_source_windowed, kernel_bank_from_table, lambda_grid

BASE = REPO / "data/sir_edff"; CALIB = BASE / "calib/dr1_3025"
KER = REPO / "experiments/grism/nisps_kernel_fit_kfit2.npz"
dither = int(sys.argv[1]) if len(sys.argv) > 1 else 0
fr = load_frame(BASE, dither, "23", CALIB)
cat = catalog_for_frame(fr, sky_catalog(BASE))
mos = cube_data.load("/stage/irsa-jointproc-data00/JAISP/grism_cube/det23_3025")
# isolated galaxy, H 18.5-19.5, trace fully on the detector, no catalogue neighbour within 8"
ra = np.array([s["ra"] for s in cat]); dec = np.array([s["dec"] for s in cat])
for s in cat:
    h = s["mags"].get("H", 99)
    if not (18.5 < h < 19.5) or s["bb1"] is None or s["bb1"][0, 0] < 50 or s["bb1"][1, 0] > 1990 or not (300 < s["bb1"][0, 1] < 1700):
        continue
    sep = np.hypot((ra - s["ra"]) * np.cos(np.deg2rad(s["dec"])), dec - s["dec"]) * 3600
    if (sep < 8).sum() == 1:
        break
print("source", s["id"], "H", s["mags"].get("H"), "bb1", s["bb1"].round(1).tolist())
mx, my = mos["wcs"].world_to_pixel_values(s["ra"], s["dec"]); cx, cy = int(round(float(mx))), int(round(float(my)))
h = 30
stamp = mos["vis"][cy - h:cy + h + 1, cx - h:cx + h + 1].copy()
iso = dict(mos); iso["vis"] = np.zeros_like(mos["vis"]); iso["vis"][cy - h:cy + h + 1, cx - h:cx + h + 1] = stamp
iso["vis_cov"] = np.ones_like(mos["vis_cov"])
r0 = int(s["bb1"][0, 1]) - 20; r1 = int(s["bb1"][1, 1]) + 20
t = time.time()
cf = CubeFrame(fr, "23", iso, (r0, r1), str(KER))
print(f"setup {time.time() - t:.0f}s, nodes {len(cf.nodes)}")
K = 8; rng = np.random.default_rng(1); c = torch.tensor(rng.uniform(0.5, 1.5, K), dtype=torch.float32)
a = c[:, None, None].expand(K, cf.Hd, cf.Wd).contiguous()
B1 = torch.tensor(bspline_basis(cf.lam, K), dtype=torch.float32)
vals1 = [B1 * torch.tensor(cf.g1 == g, dtype=torch.float32)[None] * cf.dl1 for g in range(3)]
vals0 = [torch.zeros(K, len(cf.lam0)) for g in range(3)]
t = time.time(); img = cf.disperse(cf.Vg, a, vals1, vals0).numpy(); print(f"cube render {time.time() - t:.2f}s")
# per-source reference on the 13.4 A grid
lam = lambda_grid()
S = torch.tensor((c.numpy()[:, None] * bspline_basis(lam, K)).sum(0), dtype=torch.float32)
wc = mos["wcs"].deepcopy(); wc.wcs.crpix = wc.wcs.crpix - np.array([cx - h, cy - h])
tr = SourceTrace(fr["geo"], "23", s["ra"], s["dec"], wc, stamp.shape, lam, order=1)
ref = render_source_windowed(torch.tensor(stamp), S, tr, (0, r0), (2040, r1), kernels=kernel_bank_from_table(lam, KER)).numpy()
print(f"total flux cube {img.sum():.4g} ref {ref.sum():.4g} ratio {img.sum() / ref.sum():.4f}")
m = ref > 0.02 * ref.max()
print(f"rel rms difference in trace px {np.sqrt(np.mean((img[m] - ref[m]) ** 2)) / np.sqrt(np.mean(ref[m] ** 2)):.4f}; max |diff|/max {np.abs(img - ref).max() / ref.max():.4f}")
pc = img.sum(1); pr = ref.sum(1); yc = lambda p: (p * np.arange(len(p))).sum() / p.sum()
print(f"cross-dispersion centroid cube {yc(pc):.3f} ref {yc(pr):.3f}; widths {np.sqrt((pc * (np.arange(len(pc)) - yc(pc)) ** 2).sum() / pc.sum()):.3f} {np.sqrt((pr * (np.arange(len(pr)) - yc(pr)) ** 2).sum() / pr.sum()):.3f}")
xs = img.sum(0); xr = ref.sum(0); print(f"dispersion centroid cube {yc(xs):.3f} ref {yc(xr):.3f}")
np.savez(REPO / f"experiments/grism/cube_validate_d{dither}.npz", cube=img, ref=ref)
