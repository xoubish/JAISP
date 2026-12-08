"""Image-conditioned emission-line finder in the 2D grism frames.

For every catalogue source and every dither:
  1. predicted zeroth-order blobs of all catalogue sources are masked, and pixels on bright or
     fast-changing continuum (trace ends, neighbour edges) are down-weighted;
  2. the source's own VIS image (blurred by the NISP-S kernel, rebinned to detector pixels) is used as a
     matched filter, evaluated along the source's first-order trace -> flux and error per wavelength,
     and the continuum is removed with a running median along the trace;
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
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter1d, median_filter, minimum_filter1d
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


def continuum_1d(f, ok, width):
    """Running median of f along the trace (invalid samples interpolated over)."""
    if ok.sum() < 20:
        return np.zeros_like(f)
    x = np.arange(len(f))
    g = np.interp(x, x[ok], f[ok])
    return median_filter(g, width, mode="nearest")


def structure_variance(sci, bad, fgrad=0.5, flevel=0.03):
    """Extra variance where the continuum under a pixel is bright or changes quickly along the dispersion
    (trace ends, edges of tilted neighbour traces, unmasked blobs).  The continuum is a 15-px running median,
    so emission lines themselves do not raise it."""
    s = np.where(bad, np.nan, sci)
    s = np.where(bad, median_filter(np.nan_to_num(s), size=(1, 9)), s)
    c = median_filter(s, size=(1, 15), mode="nearest")
    rng = maximum_filter1d(c, 21, axis=1) - minimum_filter1d(c, 21, axis=1)
    return (fgrad * rng) ** 2 + (flevel * c) ** 2


def zeroth_order_mask(shape, cat, hmax, pad):
    """True on the predicted zeroth-order blobs of all catalogue sources brighter than hmax."""
    m = np.zeros(shape, bool)
    for s in cat:
        h = s["mags"].get("H", 99.0)
        if s["bb0"] is None or h > hmax:
            continue
        p = pad + int(2 * max(0.0, 19.0 - h))            # bigger blobs for bright sources
        x0, y0 = np.floor(s["bb0"][0]).astype(int) - p; x1, y1 = np.ceil(s["bb0"][1]).astype(int) + p + 1
        m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return m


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


def filter_trace(R, ivar, tr, T, medwidth):
    """Matched filter of template T along trace positions tr (L, 2), continuum removed along the trace
    (all traces of a frame are parallel, so this also removes neighbours' continua in tilted dithers).
    Returns num, den (L,), NaN off-detector."""
    L = len(tr); num = np.full(L, np.nan); den = np.full(L, np.nan)
    on = (tr[:, 0] > TH + 1) & (tr[:, 0] < R.shape[1] - TH - 2) & (tr[:, 1] > TH + 1) & (tr[:, 1] < R.shape[0] - TH - 2)
    if on.sum() < 20:
        return num, den
    x0 = int(np.floor(tr[on, 0].min())) - TH - 1; x1 = int(np.ceil(tr[on, 0].max())) + TH + 2
    y0 = int(np.floor(tr[on, 1].min())) - TH - 1; y1 = int(np.ceil(tr[on, 1].max())) + TH + 2
    r = R[y0:y1, x0:x1]; w = ivar[y0:y1, x0:x1]
    N = fftconvolve(r * w, T[::-1, ::-1], mode="same"); D = fftconvolve(w, (T ** 2)[::-1, ::-1], mode="same")
    c = [tr[on, 1] - y0, tr[on, 0] - x0]
    n_ = map_coordinates(N, c, order=1); d_ = np.maximum(map_coordinates(D, c, order=1), 0)
    ok = d_ > 0.3 * np.median(d_[d_ > 0]) if (d_ > 0).any() else d_ > 0     # drop samples that are mostly masked
    f = np.where(ok, n_ / np.where(ok, d_, 1.0), 0.0)
    f = f - continuum_1d(f, ok, medwidth)
    num[on] = np.where(ok, f * d_, np.nan); den[on] = np.where(ok, d_, np.nan)
    return num, den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="23")
    ap.add_argument("--dithers", default="0,1,2,3")
    ap.add_argument("--hmax", type=float, default=24.0)
    ap.add_argument("--medwidth", type=int, default=61, help="continuum running-median width [det px]")
    ap.add_argument("--radius", type=float, default=1.5, help="template radius [arcsec]")
    ap.add_argument("--z0mag", type=float, default=22.0, help="mask zeroth orders of sources brighter than this H")
    ap.add_argument("--z0pad", type=int, default=3)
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
        full = catalog_for_frame(fr, sky)
        z0 = zeroth_order_mask(fr["sci"].shape, full, args.z0mag, args.z0pad)
        fr["R"] = fr["sci"]
        fr["ivar"] = np.where(fr["bad"] | z0, 0.0, 1.0 / (fr["var"] + structure_variance(fr["sci"], fr["bad"])))
        frames[d] = fr
        cats[d] = {s["id"]: s for s in full if s["bb1"] is not None}
        print(f"dither {d} {fr['grism']} tilt {fr['tilt']}: {len(cats[d])} first-order traces, zeroth-order mask {z0.mean():.3f}", flush=True)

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
                num[m, k, a], den[m, k, a] = filter_trace(fr["R"], fr["ivar"], tr, tt, args.medwidth)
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
