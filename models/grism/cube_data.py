"""Sky mosaics feeding the pixel-cube grism model.

Builds, on one TAN grid (projection of MER tile 102044185, 0.1"/px):
  vis      : VIS image, detection-masked and clipped >= 0 (morphology of the cube), 0.1"/px
  vis_cov  : 1 where some JAISP tile covers the pixel
  nir      : Y, J, H images binned 3x3 (0.3"/px) + their variances (photometric anchor)
  feat     : frozen foundation (v11, 10-band) bottleneck features, PCA-compressed, 0.4"/px (4x4 VIS px)

Each output pixel takes the JAISP tile whose centre is nearest (tiles overlap by 50%, so edges are avoided).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, binary_dilation
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
REF_CRVAL = (52.9869515, -28.0)
PIX = 0.1 / 3600.0
FEAT_DOWN = 4
NIR_BIN = 3


def ref_wcs(crpix):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]; w.wcs.crval = list(REF_CRVAL); w.wcs.crpix = list(crpix)
    w.wcs.cd = np.array([[-PIX, 0.0], [0.0, PIX]]); w.wcs.cunit = ["deg", "deg"]
    return w


def _tile_wcs(d, band="VIS"):
    return WCS(fits.Header.fromstring(str(d[f"wcs_{band}"].item())))


def build(ra_range, dec_range, out_dir, tile_dir=REPO / "data/euclid_tiles_all_q1",
          feat_dir=REPO / "data/cached_features_v11_q1", n_pca=32, det_snr=1.5, margin_deg=0.005, device="cuda"):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(Path(tile_dir) / "*_euclid.npz")))
    cen = np.array([[float(np.load(f)["ra_center"]), float(np.load(f)["dec_center"])] for f in files])
    ra0, ra1 = ra_range[0] - margin_deg, ra_range[1] + margin_deg
    de0, de1 = dec_range[0] - margin_deg, dec_range[1] + margin_deg
    # output grid: corners in the reference projection
    w0 = ref_wcs([1.0, 1.0])
    cx, cy = w0.world_to_pixel_values(np.array([ra0, ra1, ra0, ra1]), np.array([de0, de0, de1, de1]))
    x0, y0 = int(np.floor(cx.min())), int(np.floor(cy.min()))
    nx = int(np.ceil(cx.max())) - x0 + 1; ny = int(np.ceil(cy.max())) - y0 + 1
    nx += (-nx) % (FEAT_DOWN * NIR_BIN); ny += (-ny) % (FEAT_DOWN * NIR_BIN)
    wcs = ref_wcs([1.0 - x0, 1.0 - y0])
    print(f"mosaic {nx} x {ny} px at 0.1\" ({nx * 0.1 / 60:.1f}' x {ny * 0.1 / 60:.1f}')", flush=True)
    sel = np.where((cen[:, 0] > ra0 - 0.03) & (cen[:, 0] < ra1 + 0.03) & (cen[:, 1] > de0 - 0.03) & (cen[:, 1] < de1 + 0.03))[0]
    tree = cKDTree(np.column_stack([cen[sel, 0] * np.cos(np.deg2rad(-28.1)), cen[sel, 1]]))
    # owner tile per output pixel, decided on the feature grid (0.4") and upsampled
    fx = np.arange(nx // FEAT_DOWN) * FEAT_DOWN + (FEAT_DOWN - 1) / 2; fy = np.arange(ny // FEAT_DOWN) * FEAT_DOWN + (FEAT_DOWN - 1) / 2
    FX, FY = np.meshgrid(fx, fy)
    fra, fdec = wcs.pixel_to_world_values(FX, FY)
    _, own_f = tree.query(np.column_stack([fra.ravel() * np.cos(np.deg2rad(-28.1)), fdec.ravel()]))
    own_f = own_f.reshape(FX.shape)
    vis = np.zeros((ny, nx), np.float32); cov = np.zeros((ny, nx), bool)
    nir = np.zeros((3, ny // NIR_BIN, nx // NIR_BIN), np.float32); nirv = np.full_like(nir, 1e10)
    feat = None; samples = []
    for k, ti in enumerate(sel):
        cells = np.argwhere(own_f == k)
        if len(cells) == 0:
            continue
        d = np.load(files[ti], allow_pickle=True)
        tw = _tile_wcs(d)
        # VIS-grid output pixels owned by this tile
        fy0, fx0 = cells.min(0); fy1, fx1 = cells.max(0) + 1
        oy0, oy1, ox0, ox1 = fy0 * FEAT_DOWN, fy1 * FEAT_DOWN, fx0 * FEAT_DOWN, fx1 * FEAT_DOWN
        own_vis = np.kron(own_f[fy0:fy1, fx0:fx1] == k, np.ones((FEAT_DOWN, FEAT_DOWN), bool))
        OX, OY = np.meshgrid(np.arange(ox0, ox1), np.arange(oy0, oy1))
        ra, dec = wcs.pixel_to_world_values(OX, OY)
        tx, ty = tw.world_to_pixel_values(ra, dec)
        inside = (tx >= 0) & (ty >= 0) & (tx <= 1083) & (ty <= 1083) & own_vis
        img = np.nan_to_num(d["img_VIS"]).astype(np.float32); var = np.nan_to_num(d["var_VIS"], nan=1e10).astype(np.float32)
        # detection mask on the tile: smoothed S/N above det_snr, dilated
        sm = gaussian_filter(img, 1.5); smn = np.sqrt(gaussian_filter(var, 1.5) / (4 * np.pi * 1.5 ** 2))
        det = binary_dilation(sm > det_snr * smn, iterations=2)
        vplus = np.where(det, np.clip(img, 0, None), 0.0).astype(np.float32)
        ix = np.clip(np.round(tx).astype(int), 0, 1083); iy = np.clip(np.round(ty).astype(int), 0, 1083)
        blk = vis[oy0:oy1, ox0:ox1]; blk[inside] = vplus[iy[inside], ix[inside]]
        cb = cov[oy0:oy1, ox0:ox1]; cb[inside] = True
        # NIR anchor images binned to 0.3"
        for b, band in enumerate("YJH"):
            im = np.nan_to_num(d[f"img_{band}"]).astype(np.float32); vv = np.nan_to_num(d[f"var_{band}"], nan=1e10).astype(np.float32)
            full = np.zeros((oy1 - oy0, ox1 - ox0), np.float32); fullv = np.full_like(full, 1e10)
            full[inside] = im[iy[inside], ix[inside]]; fullv[inside] = vv[iy[inside], ix[inside]]
            # bin 3x3 where the bin is fully owned
            by0, bx0 = -(-oy0 // NIR_BIN), -(-ox0 // NIR_BIN); by1, bx1 = oy1 // NIR_BIN, ox1 // NIR_BIN
            if by1 <= by0 or bx1 <= bx0:
                continue
            sub = full[by0 * NIR_BIN - oy0:by1 * NIR_BIN - oy0, bx0 * NIR_BIN - ox0:bx1 * NIR_BIN - ox0]
            subv = fullv[by0 * NIR_BIN - oy0:by1 * NIR_BIN - oy0, bx0 * NIR_BIN - ox0:bx1 * NIR_BIN - ox0]
            subi = inside[by0 * NIR_BIN - oy0:by1 * NIR_BIN - oy0, bx0 * NIR_BIN - ox0:bx1 * NIR_BIN - ox0]
            h, w_ = sub.shape[0] // NIR_BIN, sub.shape[1] // NIR_BIN
            s = sub.reshape(h, NIR_BIN, w_, NIR_BIN).sum((1, 3)); sv = subv.reshape(h, NIR_BIN, w_, NIR_BIN).sum((1, 3))
            ok = subi.reshape(h, NIR_BIN, w_, NIR_BIN).all((1, 3))
            nir[b, by0:by1, bx0:bx1][ok] = s[ok]; nirv[b, by0:by1, bx0:bx1][ok] = sv[ok]
        # foundation features (262x262 per 1084 VIS px), bilinear at the owned feature cells
        tid = Path(files[ti]).name.replace("_euclid.npz", "")
        fp = Path(feat_dir) / f"{tid}_aug0.pt"
        if not fp.exists():
            continue
        fe = torch.load(fp, map_location="cpu", weights_only=False)["features"].float()        # (C,262,262)
        C, fh, fw = fe.shape
        if feat is None:
            feat = np.zeros((C, ny // FEAT_DOWN, nx // FEAT_DOWN), np.float16)
        cra, cdec = wcs.pixel_to_world_values(cells[:, 1] * FEAT_DOWN + (FEAT_DOWN - 1) / 2, cells[:, 0] * FEAT_DOWN + (FEAT_DOWN - 1) / 2)
        vx, vy = tw.world_to_pixel_values(cra, cdec)
        gx = ((vx + 0.5) * fw / 1084 - 0.5) / (fw - 1) * 2 - 1; gy = ((vy + 0.5) * fh / 1084 - 0.5) / (fh - 1) * 2 - 1
        grid = torch.tensor(np.stack([gx, gy], -1), dtype=torch.float32)[None, None]
        v = F.grid_sample(fe[None], grid, align_corners=True, padding_mode="border")[0, :, 0].numpy()   # (C,N)
        feat[:, cells[:, 0], cells[:, 1]] = v.astype(np.float16)
        samples.append(v[:, np.random.default_rng(k).choice(v.shape[1], min(200, v.shape[1]), replace=False)])
        if k % 50 == 0:
            print(f"  tile {k}/{len(sel)}", flush=True)
    # PCA of the features
    S = np.concatenate(samples, 1).T.astype(np.float64)
    mu = S.mean(0); U, sv, Vt = np.linalg.svd(S - mu, full_matrices=False)
    P = Vt[:n_pca]; ev = (sv[:n_pca] ** 2).sum() / (sv ** 2).sum()
    print(f"PCA: {n_pca} comps explain {ev:.3f} of the feature variance", flush=True)
    C = feat.shape[0]
    fz = feat.reshape(C, -1).astype(np.float32)
    has = np.abs(fz).sum(0) > 0
    pc = np.zeros((n_pca, fz.shape[1]), np.float32)
    pc[:, has] = (P @ (fz[:, has] - mu[:, None])).astype(np.float32)
    pc /= pc[:, has].std(1, keepdims=True) + 1e-6
    pc = pc.reshape(n_pca, ny // FEAT_DOWN, nx // FEAT_DOWN)
    np.save(out_dir / "vis.npy", vis); np.save(out_dir / "vis_cov.npy", cov)
    np.save(out_dir / "nir.npy", nir); np.save(out_dir / "nir_var.npy", nirv)
    np.save(out_dir / "feat_pca.npy", pc.astype(np.float16)); np.save(out_dir / "feat_has.npy", has.reshape(ny // FEAT_DOWN, nx // FEAT_DOWN))
    (out_dir / "meta.json").write_text(json.dumps(dict(crval=REF_CRVAL, crpix=[float(c) for c in wcs.wcs.crpix], pix_deg=PIX,
                                                       shape=[ny, nx], feat_down=FEAT_DOWN, nir_bin=NIR_BIN, n_pca=n_pca,
                                                       pca_explained=float(ev), det_snr=det_snr)))
    return out_dir


def load(out_dir):
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    m = dict(meta=meta, wcs=ref_wcs(meta["crpix"]))
    for k in ("vis", "vis_cov", "nir", "nir_var", "feat_pca", "feat_has"):
        m[k] = np.load(out_dir / f"{k}.npy")
    return m


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ra", default="52.9060,53.2677"); ap.add_argument("--dec", default="-28.3602,-27.9022")
    ap.add_argument("--out", default="/stage/irsa-jointproc-data00/JAISP/grism_cube/det23_3025")
    a = ap.parse_args()
    build([float(v) for v in a.ra.split(",")], [float(v) for v in a.dec.split(",")], a.out)
