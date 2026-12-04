"""Image-conditioned emission-line finder in the 2D grism frames.

For every catalogue source and every dither:
  1. continuum is removed from the frame with a running median along the dispersion direction;
  2. the source's own VIS image (blurred by the NISP-S kernel, rebinned to detector pixels) is used as a
     matched filter, evaluated along the source's first-order trace -> line flux and error per wavelength;
  3. dithers are combined in wavelength (the only place where a real line of THIS source agrees between
     the two dispersion directions and the tilted traces).

A point-source template ("psf") is run alongside as the no-morphology control.
Output: line_finder{tag}.npz with num/den arrays (flux = num/den, S/N = num/sqrt(den)) per source x dither.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from models.grism.scene import load_frame, sky_catalog, catalog_for_frame  # noqa: E402
from models.grism import cube_data  # noqa: E402
from models.grism.cube import ref_pix  # noqa: E402

BASE = REPO / "data/sir_edff"; CALIB = BASE / "calib/dr1_3025"
LAM = 11900 + 13.4 * np.arange(531)
MOSAIC = "/stage/irsa-jointproc-data00/JAISP/grism_cube/det23_3025"
KERNEL = REPO / "experiments/grism/nisps_kernel_fit_kfit2.npz"
TH = 7                      # template half-size [det px]


def continuum_subtract(sci, bad, width):
    """Running median along x (dispersion), ignoring nothing: bad pixels are first filled with the row-local median."""
    s = np.where(bad, np.nan, sci)
    fill = median_filter(np.nan_to_num(s), size=(1, 9))
    s = np.where(bad, fill, s)
    return s - median_filter(s, size=(1, width), mode="nearest")


def det_template(vis_blur, wcs, geo, det, ra, dec, others_xy, radius_as, sub=3):
    """Source image on detector pixels (TH*2+1 square, centred on the source), unit sum. None if no VIS flux."""
    e = 2e-4
    u = ref_pix(geo, det, [ra, ra + e, ra], [dec, dec, dec + e])
    m = np.column_stack(wcs.world_to_pixel_values([ra, ra + e, ra], [dec, dec, dec + e]))
    # affine det offset -> mosaic px
    A = np.linalg.solve(np.column_stack([u[1] - u[0], u[2] - u[0]]).T, np.column_stack([m[1] - m[0], m[2] - m[0]]).T).T
    off = (np.arange((2 * TH + 1) * sub) + 0.5) / sub - 0.5 - TH
    DX, DY = np.meshgrid(off, off)
    mx = m[0, 0] + A[0, 0] * DX + A[0, 1] * DY; my = m[0, 1] + A[1, 0] * DX + A[1, 1] * DY
    H, W = vis_blur.shape
    if mx.min() < 1 or my.min() < 1 or mx.max() > W - 2 or my.max() > H - 2:
        return None
    img = map_coordinates(vis_blur, [my, mx], order=1)
    r2 = (mx - m[0, 0]) ** 2 + (my - m[0, 1]) ** 2
    keep = r2 < (radius_as / 0.1) ** 2
    for ox, oy in others_xy:                       # drop pixels closer to another catalogue source
        keep &= r2 <= (mx - ox) ** 2 + (my - oy) ** 2
    img = np.where(keep, img, 0.0)
    t = img.reshape(2 * TH + 1, sub, 2 * TH + 1, sub).sum((1, 3))
    return t / t.sum() if t.sum() > 0 else None


def psf_template(sig_px):
    y, x = np.mgrid[-TH:TH + 1, -TH:TH + 1]
    t = np.exp(-0.5 * (x ** 2 + y ** 2) / sig_px ** 2)
    return t / t.sum()


def filter_trace(R, ivar, tr, T):
    """Matched filter of template T along trace positions tr (L, 2): returns num, den (L,), NaN off-detector."""
    L = len(tr); num = np.full(L, np.nan); den = np.full(L, np.nan)
    on = (tr[:, 0] > TH + 1) & (tr[:, 0] < R.shape[1] - TH - 2) & (tr[:, 1] > TH + 1) & (tr[:, 1] < R.shape[0] - TH - 2)
    if on.sum() < 20:
        return num, den
    x0 = int(np.floor(tr[on, 0].min())) - TH - 1; x1 = int(np.ceil(tr[on, 0].max())) + TH + 2
    y0 = int(np.floor(tr[on, 1].min())) - TH - 1; y1 = int(np.ceil(tr[on, 1].max())) + TH + 2
    r = R[y0:y1, x0:x1]; w = ivar[y0:y1, x0:x1]
    N = fftconvolve(r * w, T[::-1, ::-1], mode="same"); D = fftconvolve(w, (T ** 2)[::-1, ::-1], mode="same")
    c = [tr[on, 1] - y0, tr[on, 0] - x0]
    num[on] = map_coordinates(N, c, order=1); den[on] = np.maximum(map_coordinates(D, c, order=1), 0)
    return num, den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="23")
    ap.add_argument("--dithers", default="0,1,2,3")
    ap.add_argument("--hmax", type=float, default=24.0)
    ap.add_argument("--medwidth", type=int, default=61, help="continuum running-median width [det px]")
    ap.add_argument("--radius", type=float, default=1.5, help="template radius [arcsec]")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="_det23")
    args = ap.parse_args()
    dith = [int(d) for d in args.dithers.split(",")]

    t0 = time.time()
    mosaic = cube_data.load(MOSAIC); wcs = mosaic["wcs"]
    kt = np.load(KERNEL); g = 1                      # mid-wavelength kernel group
    vis = mosaic["vis"].astype(np.float32)
    vis_blur = (1 - kt["f2"][g]) * gaussian_filter(vis, float(kt["sigma1"][g])) + kt["f2"][g] * gaussian_filter(vis, float(kt["sigma2"][g]))
    Tpsf = psf_template(0.75)                        # NISP-S core (FWHM ~1.8 det px incl. pixel)
    sky = sky_catalog(BASE)
    print(f"mosaic + catalogue loaded ({time.time() - t0:.0f}s)", flush=True)

    frames = {}; cats = {}
    for d in dith:
        fr = load_frame(BASE, d, args.det, CALIB)
        fr["R"] = continuum_subtract(fr["sci"], fr["bad"], args.medwidth)
        fr["ivar"] = np.where(fr["bad"], 0.0, 1.0 / fr["var"])
        frames[d] = fr
        cats[d] = {s["id"]: s for s in catalog_for_frame(fr, sky) if s["bb1"] is not None}
        print(f"dither {d} {fr['grism']} tilt {fr['tilt']}: {len(cats[d])} first-order traces", flush=True)

    ids = sorted(set().union(*[set(c) for c in cats.values()]))
    info = {i: next(cats[d][i] for d in dith if i in cats[d]) for i in ids}
    ids = [i for i in ids if info[i]["mags"].get("H", 99.0) < args.hmax]
    if args.limit:
        ids = ids[: args.limit]
    # neighbours for the template mask: all catalogue sources, on the mosaic grid
    allxy = np.column_stack(wcs.world_to_pixel_values([s["ra"] for s in sky], [s["dec"] for s in sky]))
    tree = cKDTree(allxy)
    print(f"{len(ids)} sources with H<{args.hmax}", flush=True)

    n = len(ids); L = len(LAM); nd = len(dith)
    num = np.full((2, n, nd, L), np.nan, np.float32); den = np.full((2, n, nd, L), np.nan, np.float32)
    has_vis = np.zeros(n, bool)
    for k, i in enumerate(ids):
        s = info[i]
        sxy = np.array(wcs.world_to_pixel_values(s["ra"], s["dec"]), float)
        nb = [allxy[j] for j in tree.query_ball_point(sxy, 2 * args.radius / 0.1 + 5) if np.hypot(*(allxy[j] - sxy)) > 0.5]
        for a, d in enumerate(dith):
            if i not in cats[d]:
                continue
            fr = frames[d]
            tr = fr["geo"].trace_pix([s["ra"]], [s["dec"]], LAM, 1, args.det)[1][0]
            T = det_template(vis_blur, wcs, fr["geo"], args.det, s["ra"], s["dec"], nb, args.radius)
            has_vis[k] |= T is not None
            for m, tt in enumerate((T if T is not None else Tpsf, Tpsf)):
                num[m, k, a], den[m, k, a] = filter_trace(fr["R"], fr["ivar"], tr, tt)
        if k % 500 == 0:
            print(f"  {k}/{n} ({time.time() - t0:.0f}s)", flush=True)
    out = REPO / f"experiments/grism/line_finder{args.tag}.npz"
    np.savez_compressed(out, ids=np.array(ids), lam=LAM, dithers=np.array(dith), num=num, den=den, has_vis=has_vis,
                        ra=np.array([info[i]["ra"] for i in ids]), dec=np.array([info[i]["dec"] for i in ids]),
                        h=np.array([info[i]["mags"].get("H", 99.0) for i in ids]), type=np.array([info[i]["type"] for i in ids]),
                        amaj=np.array([info[i]["amaj"] for i in ids]), templates=np.array(["morph", "psf"]))
    print("wrote", out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
