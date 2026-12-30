"""Precompute, on CPU and in parallel, the two inputs of train_latent_position_v2:

  --out-labels   per-tile VIS refined labels (same as precompute_vis_labels.py)
  --out-anchors  classical per-band centroids matched to VIS (same per-band
                 measurement and cuts as eval_latent_position.py, no head), in the
                 anchors npz format ({band}_ra/_dec/_raw/_snr/_tiles)

Usage:
    PYTHONPATH=models python models/astrometry2/precompute_band_anchors.py \
        --rubin-dir ... --euclid-dir ... --centernet-labels ... \
        --min-peak-snr 5 --workers 40 --out-labels X.pt --out-anchors Y.npz
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parent, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from astropy.wcs import WCS
from astrometry2.dataset import (_to_float32, discover_tile_pairs, signal_mask_in_band,
                                 RUBIN_BAND_ORDER)
from astrometry2.source_matching import safe_header_from_card_string, refine_centroids_psf_fit
from astrometry2.eval_latent_position import centroid_in_band_and_project
from astrometry2.train_latent_position import detect_and_refine_vis

BANDS = [f'rubin_{b}' for b in RUBIN_BAND_ORDER] + ['nisp_Y', 'nisp_J', 'nisp_H']
_CN = None
_ARGS = None


def _rms(var):
    return np.maximum(np.nan_to_num(np.sqrt(np.clip(_to_float32(var), 0, None)), nan=1.0), 1e-10)


def _one(pair):
    tile_id, rubin_path, euclid_path = pair
    a = _ARGS
    try:
        rdata = np.load(rubin_path, allow_pickle=True)
        edata = np.load(euclid_path, allow_pickle=True)
        vis_img = np.nan_to_num(_to_float32(edata['img_VIS']), nan=0.0)
        vis_rms = _rms(edata['var_VIS']) if 'var_VIS' in edata.files else None
        vwcs = WCS(safe_header_from_card_string(edata['wcs_VIS'].item()))
        rwcs = WCS(rdata['wcs_hdr'].item())
        if tile_id not in _CN:
            return tile_id, None, {}
        entry = _CN[tile_id]
        xy_norm = np.asarray(entry[0] if isinstance(entry, tuple) else entry, dtype=np.float32)
        H, W = vis_img.shape
        det_px = np.stack([xy_norm[:, 0] * max(W - 1, 1), xy_norm[:, 1] * max(H - 1, 1)],
                          axis=1).astype(np.float32)
        # VIS labels: training convention (precompute_vis_labels.py)
        lab = None
        lxy, lsnr = detect_and_refine_vis(
            vis_img, vwcs, nsig=4.0, smooth=1.2, min_dist=9, max_sources=800,
            refine_radius=3, flux_floor_sigma=1.5, vis_rms=vis_rms, detections_vis_px=det_px)
        if lxy.shape[0] >= 5:
            lab = {'xy': lxy.astype(np.float32), 'snr': lsnr.astype(np.float32),
                   'joint_ok': np.zeros(len(lxy), dtype=bool)}
        # Band anchors: eval convention
        out = {}
        if det_px.shape[0] < 10:
            return tile_id, lab, out
        keep = signal_mask_in_band(vis_img, det_px, radius=3)
        if keep.sum() < 10:
            return tile_id, lab, out
        vis_xy, _, _ = refine_centroids_psf_fit(vis_img, det_px[keep], radius=3, fwhm_guess=2.5)
        vis_xy = vis_xy.astype(np.float32)
        rubin_cube = rdata['img']
        rubin_var = rdata['var'] if 'var' in rdata.files else None
        for band in BANDS:
            short = band.split('_', 1)[1]
            if band.startswith('rubin_'):
                bi = RUBIN_BAND_ORDER.index(short)
                if bi >= rubin_cube.shape[0]:
                    continue
                img = np.nan_to_num(_to_float32(rubin_cube[bi]), nan=0.0)
                rms = _rms(rubin_var[bi]) if rubin_var is not None else None
                bwcs, fwhm, key = rwcs, 3.0, short
            else:
                if f'img_{short}' not in edata.files or f'wcs_{short}' not in edata.files:
                    continue
                img = np.nan_to_num(_to_float32(edata[f'img_{short}']), nan=0.0)
                rms = _rms(edata[f'var_{short}']) if f'var_{short}' in edata.files else None
                bwcs, fwhm, key = WCS(safe_header_from_card_string(edata[f'wcs_{short}'].item())), 2.5, band
            bxy, off, valid, snr = centroid_in_band_and_project(
                img, bwcs, vis_xy, vwcs, refine_radius=3, fwhm_guess=fwhm, band_rms=rms,
                min_peak_snr=(a.min_peak_snr if (band.startswith('rubin_')
                                                 or a.peak_cut_bands == 'all') else 0.0))
            if valid.sum() < 3:
                continue
            rad = np.hypot(off[valid, 0], off[valid, 1]) * 1000
            k = (rad < a.clip_mas) & (snr[valid] >= a.min_snr)
            if k.sum() < 3:
                continue
            pos = bxy[valid][k]
            ra, dec = vwcs.wcs_pix2world(pos[:, 0], pos[:, 1], 0)
            out[key] = (np.asarray(ra, np.float64), np.asarray(dec, np.float64),
                        off[valid][k].astype(np.float32), snr[valid][k].astype(np.float32))
        return tile_id, lab, out
    except Exception as exc:  # noqa: BLE001
        return tile_id, None, {'_error': str(exc)}


def main():
    global _CN, _ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument('--rubin-dir', required=True)
    ap.add_argument('--euclid-dir', required=True)
    ap.add_argument('--centernet-labels', required=True)
    ap.add_argument('--out-labels', required=True)
    ap.add_argument('--out-anchors', required=True)
    ap.add_argument('--min-peak-snr', type=float, default=5.0)
    ap.add_argument('--peak-cut-bands', choices=['rubin', 'all'], default='rubin')
    ap.add_argument('--min-snr', type=float, default=5.0)
    ap.add_argument('--clip-mas', type=float, default=200.0)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--max-tiles', type=int, default=0)
    _ARGS = ap.parse_args()
    torch.set_num_threads(1)
    cn = torch.load(_ARGS.centernet_labels, map_location='cpu', weights_only=False)
    _CN = cn['labels'] if isinstance(cn, dict) and 'labels' in cn else cn
    pairs = discover_tile_pairs(_ARGS.rubin_dir, _ARGS.euclid_dir)
    if _ARGS.max_tiles:
        pairs = pairs[:_ARGS.max_tiles]
    print(f'{len(pairs)} tile pairs, {len(_CN)} detection label tiles, {_ARGS.workers} workers', flush=True)
    labels, acc, nerr = {}, {}, 0
    with Pool(_ARGS.workers) as pool:
        for n, (tile_id, lab, out) in enumerate(pool.imap_unordered(_one, pairs, chunksize=4), 1):
            if '_error' in out:
                nerr += 1
                print(f'skip {tile_id}: {out["_error"]}', flush=True)
                continue
            if lab is not None:
                labels[tile_id] = lab
            for key, (ra, dec, raw, snr) in out.items():
                d = acc.setdefault(key, {'ra': [], 'dec': [], 'raw': [], 'snr': [], 'tiles': []})
                d['ra'].append(ra); d['dec'].append(dec); d['raw'].append(raw); d['snr'].append(snr)
                d['tiles'].append(np.full(len(ra), tile_id, dtype='U64'))
            if n % 200 == 0 or n == len(pairs):
                print(f'{n}/{len(pairs)} tiles', flush=True)
    torch.save({'labels': labels}, _ARGS.out_labels)
    cache = {f'{k}_{f}': np.concatenate(v[f]) for k, v in acc.items() for f in v}
    np.savez_compressed(_ARGS.out_anchors, **cache)
    for k, v in acc.items():
        r = np.hypot(*np.concatenate(v['raw']).T) * 1000
        print(f'  {k:>7s}  N={len(r):8d}  raw median {np.median(r):6.1f} mas')
    print(f'saved labels for {len(labels)} tiles -> {_ARGS.out_labels}; anchors -> {_ARGS.out_anchors}; {nerr} errors')


if __name__ == '__main__':
    main()
