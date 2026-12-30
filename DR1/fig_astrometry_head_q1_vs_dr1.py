"""Raw vs head-corrected cross-survey astrometric offsets: Q1 (paper Fig. 8) and DR1.

Same construction as paper/paper_figures/figure_8.ipynb, one row per data release.
usage: python DR1/fig_astrometry_head_q1_vs_dr1.py [dr1_anchors.npz] [out.png]
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

REPO = Path(__file__).resolve().parents[1]
STAGE = Path('/stage/irsa-jointproc-data00/JAISP')
Q1 = REPO / 'models/checkpoints/latent_position_v11_anchored_v11labels/anchors_centernet_v11labels_dedup.npz'
DR1 = Path(sys.argv[1]) if len(sys.argv) > 1 else STAGE / 'checkpoints/latent_position_dr1_anchored_peak5_e30/anchors_val322_best_deep.npz'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / 'DR1/figures/astrometry_head_q1_vs_dr1.png'

ROWS = [('Q1 (ECDFS, paper Fig. 8)', Q1), ('DR1 (EDF-S deep, 322 held-out tiles)', DR1)]
BRIGHT_SNR = 30; ENCLOSED_FRAC = 0.50; DROP_BANDS = ['u', 'y']; VIEW = 90; BINS = 64; SMOOTH = 2.0
BAND_DEF = [('u', '#0B1F3A'), ('g', '#143A6F'), ('r', '#1F5FA3'), ('i', '#4B8FD1'), ('z', '#8FC6FF'),
            ('y', '#00FFFF'), ('nisp_Y', '#B7B8FF'), ('nisp_J', '#E3A6D9'), ('nisp_H', '#F2A37B')]
LAB = {'nisp_Y': 'Y', 'nisp_J': 'J', 'nisp_H': 'H'}


def key(d, b, kind):
    for k in (f'{b}_{kind}', f'rubin_{b}_{kind}'):
        if k in d.files:
            return k
    raise KeyError(f'{b}_{kind}')


def frac_contour(ax, xy, col, ls, frac=ENCLOSED_FRAC):
    dra, ddec = xy[:, 0], xy[:, 1]
    if len(dra) < 80:
        return
    H, xe, ye = np.histogram2d(dra, ddec, bins=BINS, range=[[-VIEW, VIEW], [-VIEW, VIEW]])
    Hs = gaussian_filter(H.T, SMOOTH)
    ix = np.clip(np.digitize(dra, xe) - 1, 0, BINS - 1); iy = np.clip(np.digitize(ddec, ye) - 1, 0, BINS - 1)
    lvl = np.quantile(Hs[iy, ix], 1 - frac)
    xc = 0.5 * (xe[:-1] + xe[1:]); yc = 0.5 * (ye[:-1] + ye[1:]); X, Y = np.meshgrid(xc, yc)
    ax.contour(X, Y, Hs, levels=[lvl], colors=col, linewidths=2.3, linestyles=ls)


fig, axes = plt.subplots(2, 2, figsize=(15.5, 15.0))
edges = np.logspace(np.log10(4), np.log10(200), 10); cen = np.sqrt(edges[:-1] * edges[1:])
for (title, path), (axL, axR) in zip(ROWS, axes):
    d = np.load(path, allow_pickle=True)
    off = lambda b, kind: np.asarray(d[key(d, b, kind)]) * 1000.0
    axL.set_xlim(-VIEW, VIEW); axL.set_ylim(-VIEW, VIEW); axL.set_aspect('equal')
    axL.grid(True, alpha=0.5, color='0.75', lw=0.5)
    axL.axhline(0, color='0.4', ls='--', alpha=0.7, lw=1); axL.axvline(0, color='0.4', ls='--', alpha=0.7, lw=1)
    bh = []; ntot = 0
    print(f'== {title}  ({path})')
    for b, col in BAND_DEF:
        ra = off(b, 'raw'); hd = off(b, 'head_resid'); ntot += len(ra)
        mr = np.median(np.hypot(*ra.T)); mh = np.median(np.hypot(*hd.T))
        print(f'  {LAB.get(b, b):>2s}  N={len(ra):7d}  raw {mr:6.1f} -> head {mh:5.1f} mas')
        if b not in DROP_BANDS:
            frac_contour(axL, ra, col, 'dashed'); frac_contour(axL, hd, col, 'solid')
            axL.plot(*np.median(hd, axis=0), marker='x', color=col, ms=9, mew=2, linestyle='none', zorder=5)
            bh.append(mpatches.Patch(color=col, label=f"{LAB.get(b, b)}: {mr:.0f} $\\to$ {mh:.0f} mas"))
        else:
            bh.append(mpatches.Patch(color=col, label=f"{LAB.get(b, b)}: {mr:.0f} $\\to$ {mh:.0f} mas  (raw off-scale)"))
    axL.set_title(title, fontsize=13, loc='left', fontweight='bold')
    axL.set_xlabel(r'$\Delta\alpha$ (VIS $-$ band) [mas]', fontsize=12); axL.set_ylabel(r'$\Delta\delta$ (VIS $-$ band) [mas]', fontsize=12)
    sh = [Line2D([0], [0], color='k', ls='solid', lw=2.3, label='head-corrected'),
          Line2D([0], [0], color='k', ls='--', lw=2.3, label='raw'),
          Line2D([0], [0], color='k', marker='x', ms=9, mew=2, ls='none', label='head-corrected center')]
    l1 = axL.legend(handles=sh, loc='upper left', fontsize=10, framealpha=0.95, facecolor='white'); axL.add_artist(l1)
    axL.legend(handles=bh, loc='upper right', fontsize=8.0, framealpha=0.95, facecolor='white', title='band: raw $\\to$ head median')
    axL.text(0.02, 0.02, f'{int(ENCLOSED_FRAC * 100)}% enclosed', transform=axL.transAxes, fontsize=11, color='0.15',
             va='bottom', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    for b, col in BAND_DEF:
        if b in DROP_BANDS:
            continue
        s = np.asarray(d[key(d, b, 'snr')])
        for kind, ls, mk in [('raw', '--', 's'), ('head_resid', 'solid', 'o')]:
            rad = np.hypot(*off(b, kind).T)
            yv = [np.median(rad[(s >= lo) & (s < hi)]) if ((s >= lo) & (s < hi)).sum() >= 40 else np.nan
                  for lo, hi in zip(edges[:-1], edges[1:])]
            axR.plot(cen, yv, ls=ls, marker=mk, color=col, ms=3.5, lw=1.7, label=LAB.get(b, b) if kind == 'head_resid' else None)
    axR.set_xscale('log'); axR.set_yscale('log'); axR.set_ylim(1.5, 100)
    axR.set_xlabel('S/N', fontsize=12); axR.set_ylabel(r'median per-source $\Delta\theta$ [mas]', fontsize=12)
    axR.axvline(BRIGHT_SNR, color='0.5', ls=':', lw=1.2); axR.grid(True, alpha=0.3, which='both')
    h1 = [Line2D([0], [0], color='k', ls='solid', marker='o', ms=4, label='head-corrected'),
          Line2D([0], [0], color='k', ls='--', marker='s', ms=4, label='raw')]
    leg = axR.legend(handles=h1, loc='lower left', fontsize=9, framealpha=0.95); axR.add_artist(leg)
    axR.legend(fontsize=9, ncol=2, title='band', loc='upper right')
    axR.set_title(f'{ntot:,} band detections', fontsize=11, loc='right', color='0.3')
plt.tight_layout(); OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, bbox_inches='tight'); print('saved', OUT)
