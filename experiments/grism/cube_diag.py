"""Diagnostic figures for the pixel-cube grism runs (logged to W&B by cube_pilot.py)."""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.grism.cube import bspline_basis, ref_pix, NIR_BANDS


def _halves(img):
    h = img.shape[1] // 2
    return img[:, :h], img[:, h:]


@torch.no_grad()
def fig_frame(cf, model, title):
    """data / model / chi of a frame's row band (each split into two halves of the detector width)."""
    mod = model.render(cf).cpu().numpy(); d = cf.dat.cpu().numpy(); w = cf.w.cpu().numpy()
    chi = (d - mod) * np.sqrt(w); chi[w <= 0] = np.nan
    v = np.percentile(d[w > 0], [1, 99.5])
    fig, axes = plt.subplots(6, 1, figsize=(20, 11))
    for i, (img, lab, kw) in enumerate([(d, "data", dict(vmin=v[0], vmax=v[1], cmap="gray")),
                                        (mod, "model", dict(vmin=v[0], vmax=v[1], cmap="gray")),
                                        (chi, "chi", dict(vmin=-5, vmax=5, cmap="RdBu_r"))]):
        for j, part in enumerate(_halves(img)):
            ax = axes[2 * i + j]
            ax.imshow(part, origin="lower", aspect="auto", interpolation="nearest", **kw)
            ax.set_ylabel(f"{lab}\n{'x<1020' if j == 0 else 'x>1020'}", fontsize=8); ax.set_xticks([])
    good = w > 0
    fig.suptitle(f"{title}  median|chi| {np.nanmedian(np.abs(chi[good])):.2f}  |chi|>5 {np.mean(np.abs(chi[good]) > 5):.3f}", fontsize=11)
    fig.tight_layout()
    return fig


@torch.no_grad()
def fig_heldout_compare(cf, chi_cube, ref):
    """held-out frame: data, per-source model chi and cube chi on the same rows; |chi| histograms on the per-source trace mask."""
    d = cf.dat.cpu().numpy(); rchi = ref["chi"]; rtr = ref["trace"]
    w = cf.w.cpu().numpy(); chi_c = chi_cube.copy(); chi_c[w <= 0] = np.nan
    rc = rchi.copy(); rc[ref["w"] <= 0] = np.nan
    v = np.percentile(d[w > 0], [1, 99.5])
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(4, 3)
    for i, (img, lab, kw) in enumerate([(d, "held-out data", dict(vmin=v[0], vmax=v[1], cmap="gray")),
                                        (rc, "per-source model chi", dict(vmin=-5, vmax=5, cmap="RdBu_r")),
                                        (chi_c, "pixel-cube chi", dict(vmin=-5, vmax=5, cmap="RdBu_r"))]):
        ax = fig.add_subplot(gs[i, :]); ax.imshow(img, origin="lower", aspect="auto", interpolation="nearest", **kw)
        ax.set_ylabel(lab, fontsize=9); ax.set_xticks([])
    ax = fig.add_subplot(gs[3, 0])
    bins = np.linspace(0, 15, 61)
    m = rtr & (w > 0)
    ax.hist(np.abs(rchi[m]), bins, histtype="step", label=f"per-source {np.median(np.abs(rchi[m])):.2f}", density=True)
    ax.hist(np.abs(chi_cube[m]), bins, histtype="step", label=f"cube {np.median(np.abs(chi_cube[m])):.2f}", density=True)
    ax.set_yscale("log"); ax.set_xlabel("|chi| in per-source trace px"); ax.legend()
    ax = fig.add_subplot(gs[3, 1])
    ax.hexbin(np.clip(rchi[m], -15, 15), np.clip(chi_cube[m], -15, 15), gridsize=60, bins="log", cmap="viridis")
    ax.plot([-15, 15], [-15, 15], "w--", lw=0.8); ax.set_xlabel("per-source chi"); ax.set_ylabel("cube chi")
    ax = fig.add_subplot(gs[3, 2])
    # median |chi| per column bin (where along the detector does each model fail)
    xs = np.arange(0, 2040, 40)
    def prof(c):
        return [np.median(np.abs(c[:, x:x + 40][m[:, x:x + 40]])) if m[:, x:x + 40].sum() > 20 else np.nan for x in xs]
    ax.plot(xs, prof(rchi), label="per-source"); ax.plot(xs, prof(chi_cube), label="cube")
    ax.set_xlabel("detector x"); ax.set_ylabel("median |chi| (traces)"); ax.legend()
    fig.tight_layout()
    return fig


@torch.no_grad()
def fig_spectra(cf, model, sources, n=8, ap=2):
    """cube SED (aperture-summed) of the brightest sources vs their Y/J/H anchor photometry (same units)."""
    a = model.coeffs(cf)
    lam = np.linspace(9000, 20500, 400); B = torch.tensor(bspline_basis(lam, model.K), dtype=torch.float32, device=a.device)
    zp = torch.exp(model.log_zp).cpu().numpy()
    srcs = sorted(sources, key=lambda s: s["H"])[:n]
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.5 * ((n + 1) // 2), 7))
    for ax, s in zip(axes.ravel(), srcs):
        u = ref_pix(cf.fr["geo"], cf.det, s["ra"], s["dec"])[0]
        ix = int(round(u[0])) - cf.UX0; iy = int(round(u[1])) - cf.UY0
        if not (ap <= ix < cf.Wd - ap and ap <= iy < cf.Hd - ap):
            ax.set_visible(False); continue
        sl = (slice(iy - ap, iy + ap + 1), slice(ix - ap, ix + ap + 1))
        v = cf.vis_nir[sl]
        spec = (torch.einsum("khw,hw->k", a[:, sl[0], sl[1]], v) @ B).cpu().numpy()
        phot = [(cf.nir[b][sl].sum().item() / zp[b]) for b in range(3)]
        ax.plot(lam, spec, "k-", label="cube SED")
        ax.plot([np.mean(r) for r in NIR_BANDS.values()], phot, "ro", label="Y/J/H images")
        ax.axvspan(11900, 19000, color="0.9", zorder=-1)
        ax.set_title(f"H={s['H']:.1f}", fontsize=9); ax.set_xlabel("lambda [A]")
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle("cube SEDs of the brightest targets (grey = grism range)"); fig.tight_layout()
    return fig


@torch.no_grad()
def fig_calib(model, cfs):
    lam = np.linspace(11900, 19000, 300)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(lam, model._interp_thr(model.log_thr1, lam).cpu().numpy()); axes[0].set_title("1st-order throughput (learned)")
    axes[1].plot(lam, model._interp_thr(model.log_thr0, lam).cpu().numpy()); axes[1].set_title("0th-order throughput (learned)")
    x = (2 * lam - 11900 - 19000) / 7100
    for cf in cfs:
        c = cf.sens.detach().cpu().numpy()
        axes[2].plot(lam, np.exp(c[0] + c[1] * x + c[2] * (2 * x * x - 1)), label=f"frame {cf.key} {cf.fr['grism']}")
    axes[2].legend(); axes[2].set_title("per-frame sensitivity ratio")
    for ax in axes:
        ax.set_xlabel("lambda [A]")
    fig.tight_layout()
    return fig


@torch.no_grad()
def fig_sedmap(cf, model, width=700):
    """VIS (NIR-PSF matched) and the cube's H/J colour on the direct plane, central part."""
    a = model.coeffs(cf); c = model.band_c
    J = torch.einsum("khw,k->hw", a, c[:, 1]); H = torch.einsum("khw,k->hw", a, c[:, 2]); Y = torch.einsum("khw,k->hw", a, c[:, 0])
    v = cf.vis_nir.cpu().numpy()
    x0 = max(cf.Wd // 2 - width // 2, 0); sl = (slice(None), slice(x0, x0 + width))
    col = (-2.5 * torch.log10(H / J)).cpu().numpy()[sl]; colY = (-2.5 * torch.log10(J / Y)).cpu().numpy()[sl]
    vv = v[sl]; m = vv > np.percentile(vv, 90)
    fig, axes = plt.subplots(3, 1, figsize=(18, 8))
    axes[0].imshow(np.arcsinh(vv / np.percentile(vv[m], 50)), origin="lower", aspect="auto", cmap="gray"); axes[0].set_ylabel("VIS")
    for ax, cc, lab in ((axes[1], col, "J-H (cube)"), (axes[2], colY, "Y-J (cube)")):
        im = ax.imshow(np.where(m, cc, np.nan), origin="lower", aspect="auto", cmap="coolwarm",
                       vmin=np.nanpercentile(cc[m], 2), vmax=np.nanpercentile(cc[m], 98))
        ax.set_ylabel(lab); plt.colorbar(im, ax=ax, fraction=0.02)
    fig.suptitle(f"frame {cf.key}: SED head output (colours where VIS is bright)"); fig.tight_layout()
    return fig
