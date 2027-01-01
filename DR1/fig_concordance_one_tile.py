"""One tile: per-source cross-survey offsets (VIS - band) before and after the head correction.
usage: python DR1/fig_concordance_one_tile.py [anchors.npz] [tile_id] [out.png] [sigma_cut_mas]
With sigma_cut_mas, arrows are drawn only for sources whose head uncertainty is below the cut (the same sources
in both panels); the others (mostly sources with a companion within 0.6") are marked with open circles.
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
TILE = sys.argv[2] if len(sys.argv) > 2 else 'tile_x00512_y00512_tract2395_patch_43'
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else REPO / f'DR1/figures/concordance_one_tile_{TILE}.png'
SIGCUT = float(sys.argv[4]) if len(sys.argv) > 4 else None
BANDS = [('i', 'Rubin i', '#35c9ff'), ('nisp_J', 'NISP J', '#ffb347')]
PX_PER_MAS = 1.0   # arrow length: 1 VIS pixel (0.1") per mas
KEY_MAS = 50

e = np.load(REPO / f'data/euclid_tiles_edfs_b_dr1_deep_rubingrid/{TILE}_euclid.npz', allow_pickle=True)
img = e['img_VIS']; w = WCS(fits.Header.fromstring(str(e['wcs_VIS'])))
cd = w.pixel_scale_matrix; sx, sy = np.sign(cd[0, 0]), np.sign(cd[1, 1])   # RA, Dec direction on the pixel grid
d = np.load(ANCH, allow_pickle=True)
s = np.nanstd(img[np.abs(img) < 5 * np.nanstd(img)])
fig, axes = plt.subplots(1, 2, figsize=(17, 8.8), sharey=True)
for ax, kind, title in zip(axes, ['raw', 'head_resid'], ['before correction (raw)', 'after per-source head correction']):
    ax.imshow(np.arcsinh(img / (3 * s)), origin='lower', cmap='gray', vmin=-0.5, vmax=4)
    txt = []
    for b, lab, col in BANDS:
        m = d[f'{b}_tiles'] == TILE
        x, y = w.world_to_pixel_values(d[f'{b}_ra'][m], d[f'{b}_dec'][m])
        o = np.asarray(d[f'{b}_{kind}'])[m] * 1000.0
        nall = int(m.sum())
        if SIGCUT is not None:
            keep = np.asarray(d[f'{b}_sigma'])[m] * 1000.0 < SIGCUT
            ax.scatter(x[~keep], y[~keep], s=38, facecolors='none', edgecolors=col, linewidths=0.9, alpha=0.8)
            x, y, o = x[keep], y[keep], o[keep]
        ax.quiver(x, y, sx * o[:, 0] * PX_PER_MAS, sy * o[:, 1] * PX_PER_MAS, color=col, angles='xy', scale_units='xy',
                  scale=1, width=0.0028, headwidth=3.5, alpha=0.95)
        ax.plot([], [], color=col, lw=3, label=f'{lab}: N={len(o)}, median {np.median(np.hypot(*o.T)):.1f} mas'
                + (f' ({nall - len(o)} flagged, circles)' if SIGCUT is not None else ''))
        mean = o.mean(0); txt.append(f'{lab} mean ({mean[0]:+.1f}, {mean[1]:+.1f}) mas')
    x0, y0 = 60, 50
    ax.quiver([x0], [y0], [KEY_MAS * PX_PER_MAS], [0], color='w', angles='xy', scale_units='xy', scale=1, width=0.004)
    ax.text(x0, y0 + 18, f'{KEY_MAS} mas', color='w', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold'); ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.text(0.02, 0.97, '\n'.join(txt), transform=ax.transAxes, va='top', fontsize=10, color='w',
            bbox=dict(facecolor='k', alpha=0.55, edgecolor='none'))
    ax.set_xlabel('VIS pixel (0.1")', fontsize=11)
axes[0].set_ylabel('VIS pixel (0.1")', fontsize=11)
fig.suptitle(f'{TILE}: VIS $-$ band offsets ({ANCH.name})' + (f', head uncertainty < {SIGCUT:g} mas' if SIGCUT is not None else ''), fontsize=13)
plt.tight_layout(); OUT.parent.mkdir(parents=True, exist_ok=True); fig.savefig(OUT, dpi=130, bbox_inches='tight')
print('cd signs', sx, sy, 'saved', OUT)
