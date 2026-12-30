"""Cutouts of sources whose cross-survey residual stays large after the head correction.
usage: python DR1/fig_astrometry_outlier_cutouts.py [anchors.npz] [out.png] [seed]
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS

REPO = Path(__file__).resolve().parents[1]
FD = Path('/stage/irsa-jointproc-data00/JAISP/checkpoints/latent_position_dr1_anchored_peak5_e30')
ANCH = Path(sys.argv[1]) if len(sys.argv) > 1 else FD / 'anchors_val322_best_deep.npz'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / 'DR1/figures/astrometry_outlier_cutouts.png'
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
BAND, KEY = 'nisp_J', 'J'; THRESH = 100.0; N = 8
HALF = int(sys.argv[4]) if len(sys.argv) > 4 else 30   # half-size in VIS pixels (0.1"); 30 -> 6" cutouts

d = np.load(ANCH, allow_pickle=True)
res = np.asarray(d[f'{BAND}_head_resid']) * 1e3; raw = np.asarray(d[f'{BAND}_raw']) * 1e3
idx = np.flatnonzero(np.hypot(*res.T) > THRESH)
pick = np.random.default_rng(SEED).choice(idx, N, replace=False)


def stretch(c):
    s = 1.4826 * np.nanmedian(np.abs(c - np.nanmedian(c))) + 1e-12
    return np.arcsinh((c - np.nanmedian(c)) / (3 * s))


fig, axes = plt.subplots(4, N // 2 * 2, figsize=(3.1 * N, 12.8)) if False else plt.subplots(4, 4, figsize=(13.5, 14))
for n, j in enumerate(pick):
    tile = str(d[f'{BAND}_tiles'][j]); e = np.load(REPO / f'data/euclid_tiles_edfs_b_dr1_deep_rubingrid/{tile}_euclid.npz', allow_pickle=True)
    w = WCS(fits.Header.fromstring(str(e['wcs_VIS']))); cd = w.pixel_scale_matrix; sx, sy = np.sign(cd[0, 0]), np.sign(cd[1, 1])
    x, y = [float(v) for v in w.world_to_pixel_values(d[f'{BAND}_ra'][j], d[f'{BAND}_dec'][j])]
    xi, yi = int(round(x)), int(round(y))
    # offsets are VIS - band, in mas; 1 pixel = 100 mas
    bx, by = x - sx * raw[j, 0] / 100, y - sy * raw[j, 1] / 100          # raw band centroid
    cx, cy = x - sx * res[j, 0] / 100, y - sy * res[j, 1] / 100          # head-corrected band position
    for k, (name, lab) in enumerate([('img_VIS', 'VIS'), (f'img_{KEY}', f'NISP {KEY}')]):
        ax = axes[2 * (n // 4) + k, n % 4]; img = e[name]
        y0, y1, x0, x1 = max(yi - HALF, 0), min(yi + HALF + 1, img.shape[0]), max(xi - HALF, 0), min(xi + HALF + 1, img.shape[1])
        ax.imshow(stretch(img[y0:y1, x0:x1]), origin='lower', cmap='gray', vmin=-1, vmax=5, extent=[x0 - .5, x1 - .5, y0 - .5, y1 - .5])
        ax.plot(x, y, '+', color='#35c9ff', ms=14, mew=1.3, label='VIS position')
        ax.plot(bx, by, 'x', color='#ffb347', ms=9, mew=1.3, label=f'{KEY} centroid (raw)')
        ax.plot(cx, cy, 'o', mfc='none', color='#7CFC00', ms=9, mew=1.2, label='head-corrected')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'{lab}   #{n + 1}' if k else f'{lab}   #{n + 1}   raw {np.hypot(*raw[j]):.0f} / after {np.hypot(*res[j]):.0f} mas',
                     fontsize=9.5)
        if k == 0:
            ax.text(0.03, 0.04, f'S/N {d[f"{BAND}_snr"][j]:.0f}', transform=ax.transAxes, color='w', fontsize=9)
    print(n + 1, tile, f'x={x:.0f} y={y:.0f} raw={np.hypot(*raw[j]):.0f} resid={np.hypot(*res[j]):.0f} snr={d[f"{BAND}_snr"][j]:.1f}')
axes[0, 0].legend(loc='upper left', fontsize=7.5, framealpha=0.85)
fig.suptitle(f'NISP {KEY} anchors with residual > {THRESH:.0f} mas after correction ({len(idx):,} of {len(res):,}); {(2 * HALF + 1) / 10:.1f}" cutouts, random draw',
             fontsize=13)
plt.tight_layout(); fig.savefig(OUT, dpi=120, bbox_inches='tight'); print('saved', OUT)
