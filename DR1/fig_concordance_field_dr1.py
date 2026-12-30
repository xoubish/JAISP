"""DR1 concordance field (HGP fit), before and after the per-source head correction.

Same construction as paper/paper_figures/figure_9_concordance.ipynb (paper 1, Fig. 10), one
figure per offset kind, both on the colour scale set by the raw field.
usage: python DR1/fig_concordance_field_dr1.py [hgp_raw.fits] [hgp_headresid.fits] [out_prefix]
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter

REPO = Path(__file__).resolve().parents[1]
FD = Path('/stage/irsa-jointproc-data00/JAISP/checkpoints/latent_position_dr1_anchored_peak5_e30')
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else FD / 'hgp_val322_best_deep_raw_supertight.fits'
RES = Path(sys.argv[2]) if len(sys.argv) > 2 else FD / 'hgp_val322_best_deep_headresid_supertight.fits'
PREFIX = sys.argv[3] if len(sys.argv) > 3 else str(REPO / 'DR1/figures/concordance_field_dr1')

MAPS = [('R', 'Rubin r'), ('NISP_J', 'NISP J')]
COV_MASK_ARCSEC = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0   # 300 for sparse held-out tiles; paper 1 (contiguous) used 45
SMOOTH_ARCSEC = 60.0
HIER = [('COMMON', 'common', '#b22222'), ('GROUP_RUBIN', 'Rubin', '#1f5fa3'), ('GROUP_NISP', 'NISP', '#d18b20')]
BANDS = [('BAND_U', 'u'), ('BAND_G', 'g'), ('BAND_R', 'r'), ('BAND_I', 'i'), ('BAND_Z', 'z'), ('BAND_Y', 'y'),
         ('BAND_NISP_Y', 'Y'), ('BAND_NISP_J', 'J'), ('BAND_NISP_H', 'H')]


def nan_smooth(a, sig_px):
    m = np.isfinite(a).astype(float); a0 = np.where(np.isfinite(a), a, 0.0)
    num = gaussian_filter(a0 * m, sig_px); den = gaussian_filter(m, sig_px)
    out = np.where(den > 0.05, num / np.maximum(den, 1e-6), np.nan)
    return np.where(m > 0, out, np.nan)


def load_field(path, dra_name, dde_name):
    with fits.open(path) as h:
        dra = np.asarray(h[dra_name].data) * 1000.0; dde = np.asarray(h[dde_name].data) * 1000.0
        cov = np.asarray(h['COVERAGE'].data)
        cd = abs(float(h[dra_name].header.get('CDELT1', 1 / 3600.))) * 3600.0
    mask = cov > COV_MASK_ARCSEC
    dra = np.where(mask, np.nan, dra); dde = np.where(mask, np.nan, dde)
    sig = SMOOTH_ARCSEC / cd; dra = nan_smooth(dra, sig); dde = nan_smooth(dde, sig)
    mag = np.hypot(dra, dde); H, W = mag.shape
    return dra, dde, mag, [-W * cd / 120.0, W * cd / 120.0, -H * cd / 120.0, H * cd / 120.0]


def draw_field(ax, dra, dde, mag, ext, title, vmax, ylabel=False):
    ax.set_facecolor('0.85')
    im = ax.imshow(mag, origin='lower', extent=ext, cmap='magma', vmin=0, vmax=vmax, aspect='equal')
    H, W = mag.shape; step = max(H, W) // 20
    ys = np.arange(step // 2, H, step); xs = np.arange(step // 2, W, step); X, Y = np.meshgrid(xs, ys)
    xa = ext[0] + (X + 0.5) / W * (ext[1] - ext[0]); ya = ext[2] + (Y + 0.5) / H * (ext[3] - ext[2])
    ax.quiver(xa, ya, dra[Y, X], dde[Y, X], color='white', scale=vmax * 18, width=0.005, alpha=0.9)
    med = np.nanmedian(mag)
    ax.set_title(f'{title}   (median |field| {med:.1f} mas)', fontsize=12, fontweight='bold')
    ax.set_xlabel(r'$\Delta$RA [arcmin]', fontsize=11)
    if ylabel: ax.set_ylabel(r'$\Delta$Dec [arcmin]', fontsize=11)
    else: ax.tick_params(labelleft=False)
    return im


def fields(path):
    out = [load_field(path, f'{b}.DRA', f'{b}.DDE') for b, _ in MAPS]
    out.append(load_field(path, 'COMP_COMMON_DRA', 'COMP_COMMON_DDE'))
    return out


def rms(path):
    comp = json.load(open(str(path) + '.json'))['output']['components']
    return [comp[k]['field_rms_mas'] for k, *_ in HIER + BANDS]


fr = fields(RAW); fh = fields(RES)
vmax = np.nanpercentile(np.concatenate([f[2][np.isfinite(f[2])] for f in fr]), 97)
ymax = 1.15 * max(rms(RAW))
titles = [t for _, t in MAPS] + ['common component']
for tag, label, path, fl in [('before', 'before correction (raw offsets)', RAW, fr),
                             ('after', 'after per-source head correction', RES, fh)]:
    fig = plt.figure(figsize=(16, 11))
    g = fig.add_gridspec(1, 3, left=0.06, right=0.90, top=0.93, bottom=0.45, wspace=0.03)
    axs = [fig.add_subplot(g[0, 0])]; axs += [fig.add_subplot(g[0, i], sharey=axs[0]) for i in (1, 2)]
    for i, (ax, f, t) in enumerate(zip(axs, fl, titles)):
        im = draw_field(ax, *f, t, vmax, ylabel=(i == 0))
    cax = fig.add_axes([0.915, 0.46, 0.013, 0.46]); fig.colorbar(im, cax=cax).set_label('|field|  [mas]', fontsize=11)
    fig.text(0.48, 0.975, f'DR1 EDF-S concordance field (HGP), {label}', ha='center', fontsize=14, fontweight='bold')
    axC = fig.add_axes([0.09, 0.07, 0.83, 0.29]); vals = rms(path)
    axC.bar(range(len(vals)), vals, color=[h[2] for h in HIER] + ['#6a6a6a'] * len(BANDS))
    for x, v in enumerate(vals):
        axC.text(x, v + 0.01 * ymax, f'{v:.1f}', ha='center', va='bottom', fontsize=9, color='0.25')
    axC.set_xticks(range(len(vals))); axC.set_xticklabels([h[1] for h in HIER] + [b[1] for b in BANDS], fontsize=11)
    axC.axvline(2.5, color='0.7', ls='--', lw=1); axC.set_ylim(0, ymax)
    axC.text(0.13, 0.93, 'shared', transform=axC.transAxes, ha='center', fontsize=10, color='0.4')
    axC.text(0.66, 0.93, 'per-band residual', transform=axC.transAxes, ha='center', fontsize=10, color='0.4')
    axC.set_ylabel('field RMS [mas]', fontsize=11)
    axC.set_title('HGP decomposition:  field = common + instrument group + band residual', fontsize=12, fontweight='bold')
    out = f'{PREFIX}_{tag}.png'; Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'{tag}: ' + ', '.join(f'{t} {np.nanmedian(f[2]):.1f}' for t, f in zip(titles, fl)) + f' mas median -> {out}')
