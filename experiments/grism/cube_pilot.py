"""Pixel-cube pilot on det23 of obs 3025: fit dithers 0-2, predict the held-out dither 3.

Same targets as the per-source benchmark (scene_test --sky-targets 0,1080,1170): sources whose 1st-order
trace lies in rows 1080-1170 of dither 0; each frame is modelled on the band of detector rows holding
those targets' traces. The held-out frame gets only nuisance fits (sensitivity copied from the training
frame of the same grism, background + global shift fitted), as in scene_test --align-holdout.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from models.grism.scene import load_frame, sky_catalog, catalog_for_frame
from models.grism import cube_data
from models.grism.cube import CubeFrame, CubeModel
sys.path.insert(0, str(REPO / "experiments/grism"))
import cube_diag

BASE = REPO / "data/sir_edff"; CALIB = BASE / "calib/dr1_3025"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mosaic", default="/stage/irsa-jointproc-data00/JAISP/grism_cube/det23_3025")
    ap.add_argument("--kernel", default=str(REPO / "experiments/grism/nisps_kernel_fit_kfit2.npz"))
    ap.add_argument("--holdout", type=int, default=3)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--anchor", type=float, default=1.0, help="weight of the Y/J/H pixel anchor")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--rows", default="0,1080,1170")
    ap.add_argument("--row-pad", type=int, default=25)
    ap.add_argument("--max-rows", type=int, default=0, help="debug: cap the band height")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ref-maps", default=str(REPO / "experiments/grism/scene_holdout_det23_d3_ssref_maps.npz"))
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--eval-every", type=int, default=50, help="held-out evaluation + figures every N iterations")
    ap.add_argument("--tag", default="")
    ap.add_argument("--lr-schedule", default="cosine", choices=["const", "cosine"],
                    help="cosine: linear warm-up then cosine decay of every group's lr to --lr-min-frac")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--lr-min-frac", type=float, default=0.03)
    ap.add_argument("--checkpoint", action="store_true", help="per-node gradient checkpointing (less GPU memory, ~1.5x time)")
    args = ap.parse_args()
    dev = args.device
    CubeFrame.checkpoint = args.checkpoint
    t0 = time.time()
    frames = [load_frame(BASE, d, "23", CALIB) for d in range(4)]
    skycat = sky_catalog(BASE)
    for fr in frames:
        fr["cat"] = catalog_for_frame(fr, skycat)
    rd, ty0, ty1 = [int(v) for v in args.rows.split(",")]
    ref = frames[rd]
    targets = {s["id"] for s in ref["cat"] if s["bb1"] is not None and s["bb1"][0, 1] >= ty0 and s["bb1"][1, 1] <= ty1
               and s["bb1"][0, 0] >= 0 and s["bb1"][1, 0] <= 2040}
    bands = {}
    for fr in frames:
        ys = [s["bb1"][:, 1] for s in fr["cat"] if s["id"] in targets and s["bb1"] is not None]
        ys = np.concatenate(ys)
        r0 = int(max(np.floor(ys.min()) - args.row_pad, 0)); r1 = int(min(np.ceil(ys.max()) + args.row_pad, 2040))
        if args.max_rows:
            r1 = min(r1, r0 + args.max_rows)
        bands[fr["dither"]] = (r0, r1)
    print(f"{len(targets)} targets; row bands per frame {bands}", flush=True)
    mosaic = cube_data.load(args.mosaic)
    cfs = {}
    for fr in frames:
        t1 = time.time()
        cfs[fr["dither"]] = CubeFrame(fr, "23", mosaic, bands[fr["dither"]], args.kernel, device=dev)
        cf = cfs[fr["dither"]]
        print(f"frame {fr['dither']} {fr['grism']}: direct plane {cf.Wd}x{cf.Hd} det px, {len(cf.nodes)} nodes, "
              f"coverage-masked px {int((~cf.cov_mask).sum())}, setup {time.time() - t1:.0f}s", flush=True)
    train = [cfs[d] for d in range(4) if d != args.holdout]; test = cfs[args.holdout]
    model = CubeModel(n_feat=mosaic["feat_pca"].shape[0], K=args.K, device=dev)
    # flux scale: match the summed model to the summed data in the first training frame
    with torch.no_grad():
        t1 = time.time()
        m = model.render(train[0]); d = train[0].dat; w = train[0].w > 0
        s = float((d[w].clamp_min(0).sum() / m[w].clamp_min(1e-12).sum()))
        model.log_scale.fill_(float(np.log(max(s, 1e-12))))
        print(f"initial render {time.time() - t1:.1f}s; flux scale {s:.3g}", flush=True)
        # anchor zero points from the initial coefficients
        for cf in train:
            pass
        a = model.coeffs(train[0])
        mm = torch.einsum("khw,kb->bhw", a, model.band_c) * train[0].vis_nir[None]
        ok = train[0].anchor_ok
        for b in range(3):
            model.log_zp[b] = float(np.log(max(float(train[0].nir[b][ok].sum() / mm[b][ok].sum().clamp_min(1e-12)), 1e-12)))
    run = None
    if args.wandb:
        try:
            import wandb
            run = wandb.init(project="jaisp-grism-cube", name=f"det23_cube{args.tag}", config=vars(args))
        except Exception as e:
            print("wandb off:", e)
    nuis = [p for cf in train for p in (cf.bkg, cf.dxy)] + [cf.sens for cf in train if cf.key != train[0].key]
    opt = torch.optim.Adam([{"params": model.head.parameters(), "lr": args.lr},
                            {"params": [model.log_scale, model.log_thr1, model.log_thr0, model.log_zp], "lr": 1e-2},
                            {"params": nuis, "lr": 1e-2}])

    def lr_factor(it):
        if args.lr_schedule == "const":
            return 1.0
        if it < args.warmup:
            return (it + 1) / args.warmup
        t = (it - args.warmup) / max(args.iters - args.warmup, 1)
        return args.lr_min_frac + (1 - args.lr_min_frac) * 0.5 * (1 + np.cos(np.pi * min(t, 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    hist = []
    print("reference per-source held-out maps:", args.ref_maps, "(exists)" if Path(args.ref_maps).exists() else "(not yet; loaded when it appears)", flush=True)
    tsrc = [dict(ra=s["ra"], dec=s["dec"], H=s["mags"].get("H", 99.0)) for s in frames[rd]["cat"] if s["id"] in targets]

    def fit_heldout(n=40):
        """held-out frame: sensitivity copied from the same-grism training frame, background + global shift fitted."""
        same = [cf for cf in train if cf.fr["grism"] == test.fr["grism"]]
        with torch.no_grad():
            test.sens.copy_(same[0].sens); test.bkg.zero_(); test.dxy.zero_()
            a_test = model.coeffs(test)
        opt2 = torch.optim.Adam([test.bkg, test.dxy], lr=2e-2)
        for _ in range(n):
            opt2.zero_grad()
            mod = model.render(test, a_test)
            l = torch.clamp(((test.dat - mod) ** 2 * test.w)[test.w > 0], max=64.0).mean()
            l.backward(); opt2.step()

    def metrics(cf, save=False):
        with torch.no_grad():
            mod = model.render(cf); src = mod - (cf.bkg[0] + cf.bkg[1] * cf.xx + cf.bkg[2] * cf.yy)
            chi = ((cf.dat - mod) * torch.sqrt(cf.w)).cpu().numpy(); w = cf.w.cpu().numpy(); good = w > 0
            noise = np.sqrt(1 / np.maximum(w, 1e-12))
            trace = (src.cpu().numpy() > 3 * noise) & good
            d = cf.dat.cpu().numpy(); chi0 = (d - np.median(d[good])) * np.sqrt(w)
        r = lambda x, m: float(np.median(np.abs(x[m]))) if m.sum() else float("nan")
        row = dict(frame=cf.key, grism=cf.fr["grism"], good=int(good.sum()), trace=int(trace.sum()),
                   all=r(chi, good), all0=r(chi0, good), traces=r(chi, trace), traces0=r(chi0, trace),
                   out5=float(np.mean(np.abs(chi[trace]) > 5)), out5_0=float(np.mean(np.abs(chi0[trace]) > 5)))
        refd = None
        ref_maps = np.load(args.ref_maps) if Path(args.ref_maps).exists() else None
        if cf is test and ref_maps is not None:
            sl = slice(cf.r0, cf.r1)
            rw = ref_maps["w"][sl]; rnoise = np.sqrt(1 / np.maximum(rw, 1e-12))
            rtrace = (ref_maps["src"][sl] > 3 * rnoise) & (rw > 0) & good
            rchi = ref_maps["chi"][sl]
            row.update(ref_trace_px=int(rtrace.sum()), cube_on_ref_traces=r(chi, rtrace), persource_on_ref_traces=r(rchi, rtrace),
                       noModel_on_ref_traces=r(chi0, rtrace), cube_out5_ref=float(np.mean(np.abs(chi[rtrace]) > 5)),
                       persource_out5_ref=float(np.mean(np.abs(rchi[rtrace]) > 5)))
            refd = dict(chi=rchi, trace=rtrace, w=rw)
            if save:
                np.savez_compressed(REPO / f"experiments/grism/cube_holdout_d{cf.key}{args.tag}_maps.npz", chi=chi, model=mod.cpu().numpy(),
                                    dat=d, w=w, ref_chi=rchi, ref_trace=rtrace, rows=np.array([cf.r0, cf.r1]))
        return row, chi, refd

    def diagnostics(it, final=False):
        """held-out score + figures (to W&B and experiments/grism/cube_figs/<tag>/)."""
        fit_heldout()
        row, chi, refd = metrics(test, save=final)
        print(f"[eval it {it}] HELD-OUT " + json.dumps(row), flush=True)
        figs = {"frame_train0": cube_diag.fig_frame(train[0], model, f"train frame {train[0].key} it {it}"),
                "frame_heldout": cube_diag.fig_frame(test, model, f"HELD-OUT frame {test.key} it {it}"),
                "spectra": cube_diag.fig_spectra(cfs[rd], model, tsrc),
                "calibration": cube_diag.fig_calib(model, train + [test]),
                "sed_map": cube_diag.fig_sedmap(cfs[rd], model)}
        if refd is not None:
            figs["heldout_vs_persource"] = cube_diag.fig_heldout_compare(test, chi, refd)
        fdir = REPO / f"experiments/grism/cube_figs/{args.tag or 'run'}"; fdir.mkdir(parents=True, exist_ok=True)
        for k, f in figs.items():
            f.savefig(fdir / f"{k}_it{it:04d}.png", dpi=80)
        if run is not None:
            import wandb
            run.log({**{f"fig/{k}": wandb.Image(f) for k, f in figs.items()},
                     **{f"heldout/{k}": v for k, v in row.items() if isinstance(v, (int, float))}}, step=it)
        import matplotlib.pyplot as plt
        plt.close("all")
        return row

    for it in range(args.iters):
        t1 = time.time()
        opt.zero_grad()
        tot = 0.0; parts = []
        for cf in train:
            a = model.coeffs(cf)
            mod = model.render(cf, a)
            chi2 = (cf.dat - mod) ** 2 * cf.w
            ok = cf.w > 0
            l = torch.clamp(chi2[ok], max=64.0).mean()
            la = model.anchor(cf, a)
            loss = l + args.anchor * la
            loss.backward()
            tot += float(loss); parts.append((float(l), float(la)))
        reg = 10.0 * ((model.log_thr1[2:] - 2 * model.log_thr1[1:-1] + model.log_thr1[:-2]) ** 2).sum() \
            + 10.0 * ((model.log_thr0[2:] - 2 * model.log_thr0[1:-1] + model.log_thr0[:-2]) ** 2).sum()
        reg.backward()
        opt.step(); sched.step()
        hist.append(tot)
        dt = time.time() - t1
        if it % 10 == 0 or it == args.iters - 1:
            print(f"it {it:4d} loss {tot:.4f} (grism, anchor per frame {[(round(x, 3), round(y, 3)) for x, y in parts]}) {dt:.1f}s/it", flush=True)
        if run is not None:
            run.log({"train/loss": tot, "train/sec_per_it": dt, "train/lr_head": opt.param_groups[0]["lr"], **{f"train/grism_chi2_{cf.key}": p[0] for cf, p in zip(train, parts)},
                     **{f"train/anchor_chi2_{cf.key}": p[1] for cf, p in zip(train, parts)},
                     "calib/log_scale": float(model.log_scale), **{f"calib/zp_{b}": float(model.log_zp[i]) for i, b in enumerate("YJH")}}, step=it)
        if args.eval_every and it > 0 and it % args.eval_every == 0:
            diagnostics(it)
    out = {test.key: diagnostics(args.iters, final=True)}
    for cf in train:
        row, _, _ = metrics(cf)
        print("TRAIN " + json.dumps(row), flush=True)
        out[cf.key] = row
    torch.save(dict(model=model.state_dict(), args=vars(args), metrics=out, hist=hist,
                    frames={cf.key: dict(sens=cf.sens.detach().cpu(), bkg=cf.bkg.detach().cpu(), dxy=cf.dxy.detach().cpu(), rows=(cf.r0, cf.r1))
                            for cf in train + [test]}),
               REPO / f"experiments/grism/cube_pilot{args.tag}.pt")
    if run is not None:
        run.summary.update({f"heldout_{k}": v for k, v in out[test.key].items() if isinstance(v, (int, float))}); run.finish()
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
