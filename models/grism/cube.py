"""Pixel-cube grism model: a spectral cube predicted from the frozen 10-band foundation features,
dispersed through the SIR geometry.

    I(s, lambda) = V(s) * sum_k a_k(s) B_k(lambda)

V = VIS image (detection-masked, >= 0: morphology), B_k = fixed non-negative B-spline basis in lambda,
a_k(s) >= 0 = per-pixel SED coefficients from a head on the foundation features (PCA-compressed).
No source catalogue enters the model: contaminants are just other pixels of the cube.

Dispersion of the cube onto a detector (one frame, a band of detector rows):
  * "direct plane" u = detector position of the 1st-order reference wavelength of a sky point;
    the trace of u at lambda is u + Delta(u, lambda), Delta smooth in u.
  * Delta is evaluated on a grid of nodes (every `cell` det px) and blended bilinearly:
        D = sum_nodes sum_{g,k} (phi_node * W_{g,k}) conv T_{node,g,k}
    with W_{g,k} = (PSF_g * V) a_k on the direct plane and T a thin trace kernel holding
    B_k(lambda) x throughput x sensitivity for the wavelengths of PSF group g (sub-pixel bilinear splat).
  * PSF_g (fitted NISP-S two-Gaussian kernel per wavelength group, 0.1" px) is applied to V on the
    mosaic once (a_k is smooth on the PSF-core scale, so PSF*(V a) ~ (PSF*V) a).
  * Direct plane: det-pixel columns (x integrated over the pixel), rows oversampled by O, pooled at the end.
  * The 0th order uses the same cube with its own throughput and node kernels.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator, BSpline

from .sir_geometry import FrameGeometry

LAM_GRISM = (11900.0, 19000.0)
NIR_BANDS = {"Y": (9500.0, 12120.0), "J": (11680.0, 15670.0), "H": (15220.0, 20210.0)}


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def ref_pix(geo: FrameGeometry, det, ra, dec):
    m = geo.opt.reference_mm(np.atleast_1d(ra), np.atleast_1d(dec), 1, apply_tilt=False).copy()
    m[:, 1] += geo.yshift_mm.get(det, 0.0)
    return geo.det.mm_to_pix(m, det)


def sky_of_pix(geo, det, px, it=25):
    """Invert the 1st-order reference mapping (sky -> det px) by Newton iterations."""
    px = np.atleast_2d(np.asarray(px, float))
    ra0, dec0 = [float(v) for v in geo.opt.wcs.wcs.crval]
    ra = np.full(len(px), ra0); dec = np.full(len(px), dec0); e = 1e-5
    for _ in range(it):
        p = ref_pix(geo, det, ra, dec)
        J = np.stack([(ref_pix(geo, det, ra + e, dec) - p) / e, (ref_pix(geo, det, ra, dec + e) - p) / e], -1)
        d = np.linalg.solve(J, (px - p)[..., None])[..., 0]
        ra += d[:, 0]; dec += d[:, 1]
        if np.abs(d).max() < 1e-12:
            break
    return ra, dec


def deltas(geo, det, ra, dec, lam, order):
    """Trace offsets (N, L, 2) in det px of `order` at `lam`, relative to the 1st-order reference position."""
    _, pos, _ = geo.trace_mm(np.atleast_1d(ra), np.atleast_1d(dec), lam, order, det_id=det)
    u = ref_pix(geo, det, ra, dec)
    return np.stack([geo.det.mm_to_pix(pos[i], det) for i in range(len(u))]) - u[:, None, :]


def bspline_basis(lam, K=8, lo=9000.0, hi=20500.0, degree=3):
    """(K, L) clamped cubic B-splines on [lo, hi], partition of unity, non-negative."""
    n_inner = K - degree - 1
    inner = np.linspace(lo, hi, n_inner + 2)[1:-1]
    t = np.concatenate([[lo] * (degree + 1), inner, [hi] * (degree + 1)])
    x = np.clip(np.asarray(lam, float), lo, hi - 1e-6)
    out = np.zeros((K, len(x)))
    for k in range(K):
        c = np.zeros(K); c[k] = 1.0
        out[k] = BSpline(t, c, degree, extrapolate=False)(x)
    return np.nan_to_num(out)


def two_gauss_filter(img, s1, s2, f2):
    return (1 - f2) * gaussian_filter(img, s1, mode="constant") + f2 * gaussian_filter(img, s2, mode="constant")


# --------------------------------------------------------------------------- #
# head
# --------------------------------------------------------------------------- #
class SEDHead(nn.Module):
    """Per-pixel MLP: foundation PCA features -> K non-negative SED coefficients."""

    def __init__(self, n_in=32, K=8, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(n_in, hidden, 1), nn.GELU(), nn.Conv2d(hidden, hidden, 1), nn.GELU(),
                                 nn.Conv2d(hidden, K, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, f):                      # (C, H, W) -> (K, H, W)
        return F.softplus(self.net(f[None])[0] + 0.5413)      # softplus(0.5413) = 1


# --------------------------------------------------------------------------- #
# per-frame precomputation
# --------------------------------------------------------------------------- #
class CubeFrame:
    checkpoint = False   # per-node gradient checkpointing in disperse (set True for tall row bands)

    def __init__(self, fr, det, mosaic, rows, kernel_npz, O=3, cell=256, lam_step=6.7, nlam0=16, margin=14,
                 device="cpu", feat_mode="bilinear"):
        self.fr = fr; self.key = fr["dither"]; self.det = det; self.O = O; self.device = device
        geo = fr["geo"]
        self.r0, self.r1 = int(rows[0]), int(rows[1])
        self.lam = np.arange(LAM_GRISM[0], LAM_GRISM[1] + 1e-6, lam_step)
        self.lam0 = np.linspace(LAM_GRISM[0], LAM_GRISM[1], nlam0)
        self.dl1 = lam_step / 13.4; self.dl0 = (LAM_GRISM[1] - LAM_GRISM[0]) / nlam0 / 13.4
        kt = np.load(kernel_npz)
        self.klam = np.asarray(kt["lam"], float)
        self.g1 = np.abs(self.lam[:, None] - self.klam[None]).argmin(1)
        self.g0 = np.abs(self.lam0[:, None] - self.klam[None]).argmin(1)
        G = len(self.klam)
        # ---- direct-plane extent (det px): every u whose 1st or 0th order reaches the row band
        cx = np.array([[x, y] for x in (0, 1020, 2040) for y in (self.r0, self.r1)], float)
        ra_c, dec_c = sky_of_pix(geo, det, cx)
        d1 = deltas(geo, det, ra_c, dec_c, self.lam, 1); d0 = deltas(geo, det, ra_c, dec_c, self.lam0, 0)
        dall = np.concatenate([d1.reshape(-1, 2), d0.reshape(-1, 2)])
        self.UX0 = int(np.floor(0 - dall[:, 0].max())) - margin; self.UX1 = int(np.ceil(2040 - dall[:, 0].min())) + margin
        self.UY0 = int(np.floor(self.r0 - dall[:, 1].max())) - margin; self.UY1 = int(np.ceil(self.r1 - dall[:, 1].min())) + margin
        Wd, Hd = self.UX1 - self.UX0, self.UY1 - self.UY0
        self.Wd, self.Hd = Wd, Hd
        # ---- coordinate maps: direct plane (det-res) -> mosaic 0.1" px, via a coarse grid
        step = 8
        gx = np.arange(self.UX0, self.UX1 + step, step, dtype=float); gy = np.arange(self.UY0, self.UY1 + step, step, dtype=float)
        GX, GY = np.meshgrid(gx, gy)
        ra, dec = sky_of_pix(geo, det, np.column_stack([GX.ravel(), GY.ravel()]))
        mx, my = mosaic["wcs"].world_to_pixel_values(ra, dec)
        imx = RegularGridInterpolator((gy, gx), mx.reshape(GX.shape), bounds_error=False, fill_value=None)
        imy = RegularGridInterpolator((gy, gx), my.reshape(GX.shape), bounds_error=False, fill_value=None)
        self._imx, self._imy = imx, imy
        # det-res grid (pixel centres)
        ux = np.arange(self.UX0, self.UX1, dtype=float); uy = np.arange(self.UY0, self.UY1, dtype=float)
        UXd, UYd = np.meshgrid(ux, uy)
        pts = np.column_stack([UYd.ravel(), UXd.ravel()])
        MXd = imx(pts).reshape(UXd.shape); MYd = imy(pts).reshape(UXd.shape)
        # jacobian (mosaic px^2 per det px^2)
        jx = np.gradient(MXd, axis=1); jy = np.gradient(MYd, axis=1); kx = np.gradient(MXd, axis=0); ky = np.gradient(MYd, axis=0)
        self.jac = float(np.median(np.abs(jx * ky - jy * kx)))
        # ---- mosaic crop + PSF-group convolved VIS
        pad = 40
        x0m = int(np.floor(MXd.min())) - pad; x1m = int(np.ceil(MXd.max())) + pad
        y0m = int(np.floor(MYd.min())) - pad; y1m = int(np.ceil(MYd.max())) + pad
        H, W = mosaic["vis"].shape
        crop = np.zeros((y1m - y0m, x1m - x0m), np.float32); cov = np.zeros_like(crop)
        sy0, sy1, sx0, sx1 = max(y0m, 0), min(y1m, H), max(x0m, 0), min(x1m, W)
        crop[sy0 - y0m:sy1 - y0m, sx0 - x0m:sx1 - x0m] = mosaic["vis"][sy0:sy1, sx0:sx1]
        cov[sy0 - y0m:sy1 - y0m, sx0 - x0m:sx1 - x0m] = mosaic["vis_cov"][sy0:sy1, sx0:sx1]
        # fine rows: u_y = UY0 + (i + 0.5)/O - 0.5 ; x integrated over the det pixel with 3 sub-samples
        uyf = self.UY0 + (np.arange(Hd * O) + 0.5) / O - 0.5
        UXf, UYf = np.meshgrid(ux, uyf)
        Vg = []
        for g in range(G):
            img = two_gauss_filter(crop, float(kt["sigma1"][g]), float(kt["sigma2"][g]), float(kt["f2"][g]))
            acc = 0.0
            for sx in (-1 / 3, 0.0, 1 / 3):
                p = np.column_stack([UYf.ravel(), UXf.ravel() + sx])
                acc = acc + self._sample(img, imx(p) - x0m, imy(p) - y0m) / 3
            Vg.append(acc.reshape(UXf.shape) * self.jac / O)        # flux per fine pixel
        self.Vg = torch.tensor(np.stack(Vg), dtype=torch.float32, device=device)           # (G, Hd*O, Wd)
        p = np.column_stack([UYf.ravel(), UXf.ravel()])
        self.cov_f = self._sample(cov, imx(p) - x0m, imy(p) - y0m).reshape(UXf.shape)
        # ---- foundation features + NIR anchor on the det-res direct plane
        fd = mosaic["meta"]["feat_down"]
        fx = (MXd + 0.5) / fd - 0.5; fy = (MYd + 0.5) / fd - 0.5
        fe = torch.tensor(mosaic["feat_pca"].astype(np.float32))
        Hf, Wf = fe.shape[1:]
        grid = torch.tensor(np.stack([fx / (Wf - 1) * 2 - 1, fy / (Hf - 1) * 2 - 1], -1), dtype=torch.float32)[None]
        self.feat = F.grid_sample(fe[None], grid, mode=feat_mode, align_corners=True)[0].to(device)   # (C, Hd, Wd)
        nb = mosaic["meta"]["nir_bin"]
        nx_ = (MXd + 0.5) / nb - 0.5; ny_ = (MYd + 0.5) / nb - 0.5
        Hn, Wn = mosaic["nir"].shape[1:]
        gridn = torch.tensor(np.stack([nx_ / (Wn - 1) * 2 - 1, ny_ / (Hn - 1) * 2 - 1], -1), dtype=torch.float32)[None]
        nir = torch.tensor(mosaic["nir"]); nirv = torch.tensor(np.minimum(mosaic["nir_var"], 1e10))
        scale = self.jac / nb ** 2
        self.nir = (F.grid_sample(nir[None], gridn, align_corners=True)[0] * scale).to(device)          # (3, Hd, Wd)
        self.nir_var = (F.grid_sample(nirv[None], gridn, align_corners=True)[0] * scale ** 2).to(device)
        # VIS matched to the NIR PSF (Gaussian, sigma 1.85 mosaic px) on the det-res plane
        vn = gaussian_filter(crop, 1.85, mode="constant")
        p = np.column_stack([UYd.ravel(), UXd.ravel()])
        self.vis_nir = torch.tensor(self._sample(vn, imx(p) - x0m, imy(p) - y0m).reshape(UXd.shape) * self.jac,
                                    dtype=torch.float32, device=device)
        covd = self._sample(cov, imx(p) - x0m, imy(p) - y0m).reshape(UXd.shape)
        self.anchor_ok = torch.tensor((covd > 0.99) & (mosaic_has(mosaic, fx, fy)), device=device)
        # ---- nodes and kernels
        self.cell = cell
        nxn = int(np.ceil(Wd / cell)) + 1; nyn = max(int(np.ceil(Hd / cell)) + 1, 2)
        self.node_x = self.UX0 + np.arange(nxn) * cell; self.node_y = self.UY0 + np.arange(nyn) * (Hd / (nyn - 1))
        nodes = np.array([[x, y] for y in self.node_y for x in self.node_x], float)
        nra, ndec = sky_of_pix(geo, det, nodes)
        D1 = deltas(geo, det, nra, ndec, self.lam, 1)       # (N, L, 2)
        D0 = deltas(geo, det, nra, ndec, self.lam0, 0)
        self.nodes = []
        for i, (nx0, ny0) in enumerate(nodes):
            self.nodes.append(dict(x=nx0, y=ny0, k1=self._splat(D1[i]), k0=self._splat(D0[i])))
        # ---- frame data (row band)
        sl = slice(self.r0, self.r1)
        self.dat = torch.tensor(fr["sci"][sl], dtype=torch.float32, device=device)
        self.w = torch.tensor(1.0 / np.clip(fr["var"][sl], 1e-3, None), dtype=torch.float32, device=device)
        self.w[torch.tensor(fr["bad"][sl], device=device)] = 0.0
        # pixels fed by sky outside the mosaic coverage: dispersed (1 - coverage) with a flat spectrum
        self.cov_mask = None
        with torch.no_grad():
            unc = torch.tensor(1.0 - np.clip(self.cov_f, 0, 1), dtype=torch.float32, device=device)
            ones = torch.ones(1, Hd, Wd, device=device)
            flat1 = torch.ones(len(self.lam), device=device); flat0 = torch.ones(len(self.lam0), device=device)
            m = self.disperse(unc[None].expand(G, -1, -1) * 1.0, ones, [flat1[None]], [flat0[None]], raw_W=True)
            self.cov_mask = (m < 0.05 * float(len(self.lam)) * 1e-3 + 1e-3)
        self.w = self.w * self.cov_mask
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, self.r1 - self.r0, device=device), torch.linspace(-1, 1, 2040, device=device), indexing="ij")
        self.xx, self.yy = xx, yy
        self.lam_n = torch.tensor((2 * self.lam - sum(LAM_GRISM)) / (LAM_GRISM[1] - LAM_GRISM[0]), dtype=torch.float32, device=device)
        self.lam0_n = torch.tensor((2 * self.lam0 - sum(LAM_GRISM)) / (LAM_GRISM[1] - LAM_GRISM[0]), dtype=torch.float32, device=device)
        # nuisance parameters
        self.sens = torch.zeros(3, device=device, requires_grad=True)
        self.bkg = torch.zeros(3, device=device, requires_grad=True)
        self.dxy = torch.zeros(2, device=device, requires_grad=True)

    @staticmethod
    def _sample(img, x, y):
        """bilinear sample of img at (x, y) (0 outside)."""
        t = torch.tensor(img, dtype=torch.float32)[None, None]
        H, W = img.shape
        g = torch.tensor(np.stack([x / (W - 1) * 2 - 1, y / (H - 1) * 2 - 1], -1), dtype=torch.float32).reshape(1, -1, 1, 2)
        return F.grid_sample(t, g, align_corners=True, padding_mode="zeros")[0, 0, :, 0].numpy()

    def _splat(self, D):
        """Sparse bilinear splat of trace positions D (L, 2) [det px] onto a kernel with det-px columns and
        O-fold rows: returns origin (oy, ox), shape (ky, kx), flat indices (L, 4), weights (L, 4)."""
        O = self.O
        x = D[:, 0]; y = D[:, 1] * O
        ox = int(np.floor(x.min())); oy = int(np.floor(y.min()))
        kx = int(np.floor(x.max())) - ox + 2; ky = int(np.floor(y.max())) - oy + 2
        fx = x - np.floor(x); fy = y - np.floor(y)
        ix = np.floor(x).astype(int) - ox; iy = np.floor(y).astype(int) - oy
        idx = np.stack([iy * kx + ix, iy * kx + ix + 1, (iy + 1) * kx + ix, (iy + 1) * kx + ix + 1], 1)
        wts = np.stack([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx], 1)
        return dict(oy=oy, ox=ox, ky=ky, kx=kx, idx=torch.tensor(idx, device=self.device), w=torch.tensor(wts, dtype=torch.float32, device=self.device))

    def _kernel(self, sp, vals):
        """vals (C, L) -> kernels (C, ky, kx)."""
        C = vals.shape[0]
        contrib = vals[:, :, None] * sp["w"][None]                        # (C, L, 4)
        T = torch.zeros(C, sp["ky"] * sp["kx"], device=vals.device, dtype=vals.dtype)
        T = T.index_add(1, sp["idx"].reshape(-1), contrib.reshape(C, -1))
        return T.reshape(C, sp["ky"], sp["kx"])

    def disperse(self, Vg, a, vals1, vals0, raw_W=False):
        """Dispersed image of the row band (fine rows pooled), without background.
        Vg (G, Hd*O, Wd) PSF-convolved VIS; a (K, Hd, Wd) SED coefficients;
        vals1: list over groups of (K, L) kernel values (zero outside the group); vals0 same for order 0."""
        O = self.O; G = Vg.shape[0]; K = a.shape[0]
        a_f = F.interpolate(a[None], scale_factor=(O, 1), mode="bilinear", align_corners=False)[0]   # (K, Hd*O, Wd)
        out = torch.zeros((self.r1 - self.r0) * O, 2040, device=self.device, dtype=torch.float32)
        Hf, Wd = Vg.shape[1], Vg.shape[2]
        cy = self.cell * O * (len(self.node_y) > 1)
        for nd in self.nodes:
            # bilinear hat support of this node in direct-plane (fine rows, det cols) coordinates
            xc = nd["x"] - self.UX0; yc = (nd["y"] - self.UY0) * O
            sx = self.cell; sy = (self.node_y[1] - self.node_y[0]) * O
            x0 = int(max(np.floor(xc - sx), 0)); x1 = int(min(np.ceil(xc + sx), Wd))
            y0 = int(max(np.floor(yc - sy), 0)); y1 = int(min(np.ceil(yc + sy), Hf))
            if x1 <= x0 or y1 <= y0:
                continue
            px = torch.clamp(1 - torch.abs(torch.arange(x0, x1, device=self.device, dtype=torch.float32) - xc) / sx, min=0)
            py = torch.clamp(1 - torch.abs(torch.arange(y0, y1, device=self.device, dtype=torch.float32) - yc) / sy, min=0)
            phi = py[:, None] * px[None, :]
            for order, vals, sp in ((1, vals1, nd["k1"]), (0, vals0, nd["k0"])):
                # which detector region does this node's output land in? skip if outside the band
                oy = y0 + sp["oy"] + self.UY0 * O - self.r0 * O; ox = x0 + sp["ox"] + self.UX0
                hh = (y1 - y0) + sp["ky"] - 1; ww = (x1 - x0) + sp["kx"] - 1
                if oy >= out.shape[0] or ox >= out.shape[1] or oy + hh <= 0 or ox + ww <= 0:
                    continue
                T = torch.cat([self._kernel(sp, v) for v in vals], 0)   # (G*K, ky, kx)
                s = (hh, ww)
                if raw_W:
                    Wreg = (Vg[:, y0:y1, x0:x1] * phi)[:, None].expand(-1, 1, -1, -1).reshape(G, y1 - y0, x1 - x0)
                    res = torch.fft.irfft2((torch.fft.rfft2(Wreg, s=s) * torch.fft.rfft2(T, s=s)).sum(0), s=s)
                elif self.checkpoint and torch.is_grad_enabled():
                    # recompute the (G*K, hh, ww) FFT intermediates in backward: memory ~ one node instead of all nodes
                    res = torch.utils.checkpoint.checkpoint(_node_conv, Vg[:, y0:y1, x0:x1], a_f[:, y0:y1, x0:x1], phi, T, s,
                                                            use_reentrant=False)
                else:
                    res = _node_conv(Vg[:, y0:y1, x0:x1], a_f[:, y0:y1, x0:x1], phi, T, s)
                # paste with clipping
                ty0, tx0 = max(oy, 0), max(ox, 0); ty1, tx1 = min(oy + hh, out.shape[0]), min(ox + ww, out.shape[1])
                out[ty0:ty1, tx0:tx1] += res[ty0 - oy:ty1 - oy, tx0 - ox:tx1 - ox]
        return out.reshape(self.r1 - self.r0, O, 2040).sum(1)


def _node_conv(Vsl, asl, phi, T, s):
    """one node: (VIS x SED coefficient x hat weight) convolved with the per-(group, basis) dispersion kernels, summed."""
    Wreg = (Vsl[:, None] * asl[None] * phi).reshape(-1, Vsl.shape[1], Vsl.shape[2])
    return torch.fft.irfft2((torch.fft.rfft2(Wreg, s=s) * torch.fft.rfft2(T, s=s)).sum(0), s=s)


def mosaic_has(mosaic, fx, fy):
    has = mosaic["feat_has"]
    ix = np.clip(np.round(fx).astype(int), 0, has.shape[1] - 1); iy = np.clip(np.round(fy).astype(int), 0, has.shape[0] - 1)
    return has[iy, ix]


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class CubeModel(nn.Module):
    def __init__(self, n_feat=32, K=8, n_thr=12, device="cpu"):
        super().__init__()
        self.K = K
        self.head = SEDHead(n_feat, K)
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.thr_knots = np.linspace(*LAM_GRISM, n_thr)
        self.log_thr1 = nn.Parameter(torch.zeros(n_thr))                     # 1st-order throughput (log), smooth
        self.log_thr0 = nn.Parameter(torch.full((n_thr,), float(np.log(0.05))))
        self.log_zp = nn.Parameter(torch.zeros(3))                            # Y/J/H anchor zero points
        lamb = np.linspace(9000, 20500, 1151)
        B = bspline_basis(lamb, K)
        self.register_buffer("band_c", torch.tensor(np.stack([B[:, (lamb >= lo) & (lamb <= hi)].mean(1)
                                                              for lo, hi in NIR_BANDS.values()], 1), dtype=torch.float32))   # (K, 3)
        self.to(device)

    def _interp_thr(self, logt, lam):
        x = torch.as_tensor(lam, dtype=torch.float32, device=logt.device)
        kn = torch.as_tensor(self.thr_knots, dtype=torch.float32, device=logt.device)
        i = torch.clamp(torch.searchsorted(kn, x) - 1, 0, len(kn) - 2)
        t = (x - kn[i]) / (kn[i + 1] - kn[i])
        return torch.exp(logt[i] * (1 - t) + logt[i + 1] * t)

    def coeffs(self, cf):
        return self.head(cf.feat) * torch.exp(self.log_scale)

    def kernel_values(self, cf):
        """per PSF group: (K, L) values for order 1 and (K, L0) for order 0, incl. frame sensitivity."""
        if not hasattr(cf, "_B1"):
            cf._B1 = torch.tensor(bspline_basis(cf.lam, self.K), dtype=torch.float32, device=cf.device)
            cf._B0 = torch.tensor(bspline_basis(cf.lam0, self.K), dtype=torch.float32, device=cf.device)
        c = cf.sens
        s1 = torch.exp(c[0] + c[1] * cf.lam_n + c[2] * (2 * cf.lam_n ** 2 - 1))
        s0 = torch.exp(c[0] + c[1] * cf.lam0_n + c[2] * (2 * cf.lam0_n ** 2 - 1))
        v1 = cf._B1 * (self._interp_thr(self.log_thr1, cf.lam) * s1 * cf.dl1)[None]
        v0 = cf._B0 * (self._interp_thr(self.log_thr0, cf.lam0) * s0 * cf.dl0)[None]
        G = cf.Vg.shape[0]
        m1 = [torch.tensor(cf.g1 == g, device=cf.device) for g in range(G)]
        m0 = [torch.tensor(cf.g0 == g, device=cf.device) for g in range(G)]
        return [v1 * m for m in m1], [v0 * m for m in m0]

    def render(self, cf, a=None):
        a = self.coeffs(cf) if a is None else a
        v1, v0 = self.kernel_values(cf)
        img = cf.disperse(cf.Vg, a, v1, v0)
        if cf.dxy.requires_grad or bool((cf.dxy != 0).any()):
            img = fourier_shift(img, cf.dxy)
        b = cf.bkg
        return img + b[0] + b[1] * cf.xx + b[2] * cf.yy

    def anchor(self, cf, a=None):
        """chi^2 of the Y/J/H images against the band-integrated cube (NIR-PSF matched), on the direct plane."""
        a = self.coeffs(cf) if a is None else a
        m = torch.einsum("khw,kb->bhw", a, self.band_c) * cf.vis_nir[None] * torch.exp(self.log_zp)[:, None, None]
        chi2 = (m - cf.nir) ** 2 / cf.nir_var.clamp_min(1e-12)
        ok = cf.anchor_ok[None].expand_as(chi2) & (cf.nir_var < 1e9)
        return torch.clamp(chi2[ok], max=64.0).mean()


def fourier_shift(img, dxy):
    H, W = img.shape
    ky = torch.fft.fftfreq(H, device=img.device)[:, None]; kx = torch.fft.rfftfreq(W, device=img.device)[None, :]
    ph = torch.exp(-2j * np.pi * (kx * dxy[0] + ky * dxy[1]))
    return torch.fft.irfft2(torch.fft.rfft2(img) * ph, s=(H, W))
