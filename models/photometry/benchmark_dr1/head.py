"""Scene-model photometry head on the DR1 native-NISP foundation.

The head is the truth-scarlet head of paper-1 era work (photometry/self_supervised/truth_scarlet: one shape per
source on a 0.1" grid, monotone profile times a bounded perturbation, per-band PSF convolution, fluxes from a
signed linear solve with a fixed robust background). What is new here:
  * inputs are wide-depth DR1 scenes (Rubin 0.2", VIS 0.1", NISP at its native 0.3"), features from the DR1
    native clip-300 foundation;
  * the rendered scene (templates and fluxes from the WIDE image) is scored against the DEEP image, whose noise is
    independent of the input and ~2.5x lower;
  * flux truth comes from real-galaxy injections (benchmark_dr1.build), not simulated profiles.

    python -m photometry.benchmark_dr1.head train --name <run> [--init <ckpt>] [--device cuda:0]
    python -m photometry.benchmark_dr1.head predict --ckpt <ckpt> --out <results/name>_inj.csv
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from photometry.self_supervised.amortised_scarlet import BN_WINDOW, MORPH_SIZE, robust_background
from photometry.self_supervised.core import BANDS
from photometry.self_supervised.scene_features import windows
from photometry.self_supervised.truth_scarlet.model import TruthScarlet, TruthScarletHead

from .data import MER_BANDS, NAT_BANDS, RUBIN_BANDS, Benchmark, S, mer_to_rubin, rubin_to_native

FOUNDATION = S / "checkpoints/jaisp_v10_dr1_edfsb_s2d_skip_ap03_ms_nisp03_c300/checkpoint_final.pt"
TRAIN_BENCH = S / "photometry_benchmark_dr1_train"
RUNS = S / "checkpoints/photometry_dr1"
TRUTH_KEY = dict(zip(BANDS, RUBIN_BANDS + ("VIS", "Yn", "Jn", "Hn")))      # head band -> truth column suffix
EUCLID = ("euclid_VIS", "euclid_Y", "euclid_J", "euclid_H")
NR = 90                                  # scene box, Rubin px (18"); multiple of 6 keeps every grid whole
MAX_SOURCES = 40
# Gaussian PSF sigma in band pixels: placeholder until measured PSFs are wired in (set_psf)
PSF_SIGMA = {**{f"rubin_{b}": 2.1 for b in RUBIN_BANDS}, "euclid_VIS": 0.85, **{f"euclid_{b}": 0.70 for b in NAT_BANDS}}
_PSF = None                              # optional callable (band, tile, depth, xy_band_px) -> kernels [N,k,k]


def set_psf(fn):
    global _PSF
    _PSF = fn


def scene_origin(x_mer, y_mer, jitter=(0, 0)):
    """Box origin (1 mod 3, inside the tile) of a scene centred near a MER pixel position."""
    out = []
    for v, j in zip((x_mer, y_mer), jitter):
        r = mer_to_rubin(v) - NR / 2 + j
        out.append(int(np.clip(3 * np.round((r - 1) / 3) + 1, 1, 3 * ((511 - NR - 1) // 3) + 1)))
    return out[0], out[1]


def make_scene(d, r0x, r0y, xy_mer, tile="", depth="wide"):
    """Scene dict in the format of photometry/self_supervised (one entry per band, all on their own grid)."""
    ne, nn = 2 * NR, 2 * NR // 3
    ex, ey = 2 * r0x + 30, 2 * r0y + 30
    nx, ny = 11 + 2 * (r0x - 1) // 3, 11 + 2 * (r0y - 1) // 3
    xy = np.asarray(xy_mer, np.float64).reshape(-1, 2)
    pr = mer_to_rubin(xy) - [r0x, r0y]
    pn = rubin_to_native(mer_to_rubin(xy)) - [nx, ny]
    bands = {}

    def entry(name, img, var, pos, scale):
        img, var = torch.from_numpy(np.array(img, np.float32)), torch.from_numpy(np.array(var, np.float32))
        mask = torch.isfinite(img) & torch.isfinite(var) & (var > 0)
        e = dict(image=torch.where(mask, img, torch.zeros_like(img)), variance=torch.where(mask, var, torch.ones_like(var)),
                 mask=mask, positions=torch.tensor(pos, dtype=torch.float32),
                 sky_to_pixel=torch.tensor([[-1 / scale, 0.], [0., 1 / scale]], dtype=torch.float32))
        if _PSF is not None:
            e["psf_kernels"] = _PSF(name, tile, depth, pos)
        else:
            e["psf_sigma"] = PSF_SIGMA[name]
        bands[name] = e

    for k, b in enumerate(RUBIN_BANDS):
        entry(f"rubin_{b}", d["rubin_img"][k, r0y:r0y + NR, r0x:r0x + NR], d["rubin_var"][k, r0y:r0y + NR, r0x:r0x + NR], pr, 0.2)
    entry("euclid_VIS", d["mer_img"]["VIS"][ey:ey + ne, ex:ex + ne], d["mer_var"]["VIS"][ey:ey + ne, ex:ex + ne], xy - [ex, ey], 0.1)
    for b in NAT_BANDS:
        entry(f"euclid_{b}", d["nat_img"][b][ny:ny + nn, nx:nx + nn], d["nat_var"][b][ny:ny + nn, nx:nx + nn], pn, 0.3)
    return dict(bands=bands)


def scene_sources(bench, tile, r0x, r0y, max_sources=MAX_SOURCES):
    """Sources of a scene: every injection in the box plus the real deep detections (brightest first).

    Returns xy (MER px), truth [N, 10] (NaN for real sources), inj_id [N] (-1 for real), edge distance (arcsec)."""
    ex, ey, ne = 2 * r0x + 30, 2 * r0y + 30, 2 * NR
    inside = lambda x, y: (x >= ex + 3) & (x < ex + ne - 3) & (y >= ey + 3) & (y < ey + ne - 3)
    g = bench.injections(tile)
    g = g[inside(g.x.values, g.y.values)]
    s = bench.src_of(tile)
    s = s[inside(s.x.values, s.y.values)].sort_values("sig_deep", ascending=False).head(max(max_sources - len(g), 0))
    xy = np.concatenate([g[["x", "y"]].values, s[["x", "y"]].values]).astype(np.float64)
    truth = np.full((len(xy), len(BANDS)), np.nan, np.float32)
    truth[:len(g)] = g[[f"true_{TRUTH_KEY[b]}" for b in BANDS]].values
    inj_id = np.concatenate([g.inj_id.values, -np.ones(len(s), int)]).astype(int)
    edge = 0.1 * np.minimum.reduce([xy[:, 0] - ex, ex + ne - 1 - xy[:, 0], xy[:, 1] - ey, ey + ne - 1 - xy[:, 1]]) if len(xy) else np.zeros(0)
    return xy, truth, inj_id, edge


class NativeEncoder:
    """Frozen DR1 foundation evaluated on the scene itself (bf16), returning per-source feature windows."""

    def __init__(self, checkpoint=FOUNDATION, device="cuda"):
        from load_foundation import load_foundation
        self.device = torch.device(device)
        self.encoder = load_foundation(str(checkpoint), device=torch.device("cpu"), freeze=True).encoder.to(self.device).eval()

    @torch.no_grad()
    def feature_views(self, scene, bottleneck_window=3, stem_window=3):
        images, rms = {}, {}
        for band, d in scene["bands"].items():
            images[band] = d["image"][None, None].float().to(self.device)
            rms[band] = torch.sqrt(d["variance"])[None, None].float().to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            bn = self.encoder(images, rms)["bottleneck"].float()
            stem = self.encoder.stems["euclid_VIS"](images["euclid_VIS"], rms["euclid_VIS"]).float()
        vis = images["euclid_VIS"]
        pos = scene["bands"]["euclid_VIS"]["positions"].to(self.device)
        ratio = pos.new_tensor([bn.shape[-1] / vis.shape[-1], bn.shape[-2] / vis.shape[-2]])
        spos = pos * pos.new_tensor([stem.shape[-1] / vis.shape[-1], stem.shape[-2] / vis.shape[-2]])
        return dict(bottleneck=windows(bn, (pos + .5) * ratio - .5, bottleneck_window), vis_stem=windows(stem, spos, stem_window))


class _Bench(Benchmark):
    def __init__(self, root):
        super().__init__(root)
        self._src = {t: g for t, g in self.src.groupby("tile")}

    def src_of(self, tile):
        return self._src.get(tile, self.src.iloc[:0])


class SceneStream(torch.utils.data.IterableDataset):
    """Endless stream of training scenes: wide-depth input, deep Euclid images as the target."""

    def __init__(self, root=TRAIN_BENCH, per_tile=6, seed=0):
        self.root, self.per_tile, self.seed = root, per_tile, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + 1000 * (info.id if info else 0) + int(time.time()) % 100000)
        bench = _Bench(self.root)
        while True:
            tile = bench.tiles[rng.integers(len(bench.tiles))]
            try:
                wide, deep = bench.load(tile, "wide"), bench.load(tile, "deep")
            except Exception:
                continue
            g = bench.injections(tile)
            for grp in rng.choice(g.group.unique(), min(self.per_tile, g.group.nunique()), replace=False):
                row = g[g.group == grp].iloc[0]
                item = build_item(bench, tile, wide, deep, row.x, row.y, rng.integers(-12, 13, 2))
                if item is not None:
                    yield item


def build_item(bench, tile, wide, deep, x, y, jitter=(0, 0)):
    r0x, r0y = scene_origin(x, y, jitter)
    xy, truth, inj_id, edge = scene_sources(bench, tile, r0x, r0y)
    if len(xy) < 2:
        return None
    scene = make_scene(wide, r0x, r0y, xy, tile, "wide")
    item = dict(scene=scene, truth=torch.from_numpy(truth), inj_id=torch.from_numpy(inj_id), edge=torch.from_numpy(edge.astype(np.float32)),
                tile=tile, r0=(r0x, r0y))
    if deep is not None:
        dscene = make_scene(deep, r0x, r0y, xy, tile, "deep")
        item["deep"] = {b: {k: dscene["bands"][b][k] for k in ("image", "variance", "mask", "positions", "sky_to_pixel")} for b in EUCLID}
    return item


def fluxes(out, n, device):
    """[N, 10] flux and error tensors from the per-band linear solves (NaN where a source had no template)."""
    f = torch.full((n, len(BANDS)), float("nan"), device=device, dtype=torch.float64)
    e = torch.full_like(f, float("nan"))
    for j, b in enumerate(BANDS):
        r = out["results"][b]
        f[r["source_indices"], j] = r["flux"]
        e[r["source_indices"], j] = r["error"]
    return f, e


def deep_term(out, item, device):
    """Mean over Euclid bands of log reduced chi2 of the wide-fitted model against the deep image."""
    terms = []
    for b in EUCLID:
        d = {k: v.to(device) for k, v in item["deep"][b].items()}
        r = out["results"][b]
        model = (out["templates"][b][:, r["source_indices"]].double() @ r["flux"]).reshape(d["image"].shape)
        bg = robust_background(d)
        bg = bg if bg is not None else d["image"][d["mask"]].median()
        chi2 = (((d["image"] - bg - model) ** 2 / d["variance"])[d["mask"]]).sum() / max(int(d["mask"].sum()), 1)
        terms.append(torch.log(chi2))
    return torch.stack(terms).mean()


def scene_loss(model, item, a):
    device = model.device
    out = model.run(item["scene"])
    f, e = fluxes(out, len(item["truth"]), device)
    truth = item["truth"].to(device).double()
    ok = torch.isfinite(truth) & torch.isfinite(f) & (item["edge"].to(device) >= a.edge)[:, None] & (truth > 0)
    L = dict(wide=out["total"].float(), deep=deep_term(out, item, device).float() if "deep" in item else f.new_zeros(()).float())
    if bool(ok.any()):
        chi = ((f - torch.where(ok, truth, torch.zeros_like(truth))) / e.detach().clamp_min(1e-30))[ok]
        L["flux"] = F.huber_loss(chi, torch.zeros_like(chi), delta=a.huber).float()
        safe = torch.where(ok, truth, torch.ones_like(truth))          # masked entries must not reach the division (NaN gradients)
        frac = ((f - safe) / safe)[ok & (safe / e.detach().clamp_min(1e-30) > a.frac_snr)]
        L["frac"] = F.huber_loss(a.frac_scale * frac, torch.zeros_like(frac), delta=a.huber).float() if len(frac) else f.new_zeros(()).float()
    else:
        L["flux"] = L["frac"] = f.new_zeros(()).float()
    L["total"] = L["flux"] + a.lambda_frac * L["frac"] + a.lambda_deep * L["deep"] + a.lambda_wide * L["wide"]
    return L, f.detach(), e.detach()


@torch.no_grad()
def _noop():
    return None


def predict(model, bench, tiles, edge=3.0, log_every=0):
    """Fluxes of every injected object of the given benchmark tiles (one scene per injection group)."""
    rows = []
    for n, tile in enumerate(tiles):
        wide = bench.load(tile, "wide")
        g = bench.injections(tile)
        for grp in g.group.unique():
            row = g[g.group == grp].iloc[0]
            item = build_item(bench, tile, wide, None, row.x, row.y)
            if item is None:
                continue
            try:
                out = model.run(item["scene"])      # needs grad for the refinement steps
            except Exception as exc:                # degenerate blend in the linear solve
                rows += [(int(i), TRUTH_KEY[b], np.nan, np.nan) for i in g[g.group == grp].inj_id for b in BANDS]
                continue
            f, e = fluxes(out, len(item["truth"]), model.device)
            f, e = f.detach().cpu().numpy(), e.detach().cpu().numpy()
            want = set(g[g.group == grp].inj_id)
            for k, i in enumerate(item["inj_id"].numpy()):
                if i in want:
                    rows += [(int(i), TRUTH_KEY[b], f[k, j], e[k, j]) for j, b in enumerate(BANDS)]
        if log_every and n % log_every == 0:
            print(f"  predict {n + 1}/{len(tiles)}", flush=True)
    return pd.DataFrame(rows, columns=["inj_id", "band", "flux", "flux_err"])


def quick_metrics(bench, table, prefix="val"):
    m = table.merge(bench.inj, on="inj_id")
    m["ratio"] = m.flux / np.array([getattr(r, f"true_{r.band}") for r in m.itertuples()])
    nm = lambda v: 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v)))
    log = {f"{prefix}/failed": float(m.flux.isna().mean())}
    for band in ("i", "VIS", "Hn", "g", "Jn"):
        for kind in ("iso", "pair", "near_real"):
            q = m[(m.band == band) & (m.kind == kind)].ratio.dropna()
            if len(q) > 5:
                log[f"{prefix}_{kind}/{band}_bias"] = float(np.median(q) - 1)
                log[f"{prefix}_{kind}/{band}_scatter"] = float(nm(q.values))
    log[f"{prefix}/scatter_mean"] = float(np.mean([v for k, v in log.items() if k.endswith("_scatter")]))
    return log


def build_head(init=None, device="cuda"):
    meta = dict(width=64, steps=2, per_band=True, implicit_psf=False, perturbation=2.0, eps_bound=1.0, centroid=True)   # A6
    state = None
    if init:
        ck = torch.load(init, map_location="cpu", weights_only=False)
        md = ck.get("metadata", {})
        meta.update({k: md[k] for k in meta if k in md})
        state = ck["head"]
    head = TruthScarletHead(**meta).to(device)
    if state is not None:
        missing, unexpected = head.load_state_dict(state, strict=False)
        print(f"init {init}: missing {len(missing)}, unexpected {len(unexpected)}", flush=True)
    return head, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "predict"])
    p.add_argument("--name", default="scene_head")
    p.add_argument("--init", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--scenes", type=int, default=40000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--val-every", type=int, default=4000)
    p.add_argument("--val-tiles", type=int, default=30)
    p.add_argument("--huber", type=float, default=3.0)
    p.add_argument("--edge", type=float, default=3.0)
    p.add_argument("--frac-snr", type=float, default=10.0)
    p.add_argument("--frac-scale", type=float, default=5.0)
    p.add_argument("--lambda-frac", type=float, default=1.0)
    p.add_argument("--lambda-deep", type=float, default=1.0)
    p.add_argument("--lambda-wide", type=float, default=0.1)
    p.add_argument("--max-tiles", type=int, default=0)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    device = torch.device(a.device)
    encoder = NativeEncoder(device=device)
    val = _Bench(Benchmark().root)

    if a.mode == "predict":
        head, meta = build_head(a.ckpt, device)
        model = TruthScarlet(head.eval(), encoder, device)
        tiles = val.tiles[:a.max_tiles] if a.max_tiles else val.tiles
        t = predict(model, val, tiles, log_every=20)
        t.to_csv(a.out, index=False)
        print(json.dumps(quick_metrics(val, t)), flush=True)
        return

    out_dir = RUNS / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    head, meta = build_head(a.init, device)
    model = TruthScarlet(head, encoder, device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.scenes // a.batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1)))))
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="jaisp-photometry", group="dr1_scene_head", name=a.name, config=vars(a), dir=str(S / "wandb"))
    loader = iter(torch.utils.data.DataLoader(SceneStream(), batch_size=None, num_workers=a.workers, prefetch_factor=4))
    seen = failed = 0
    best = float("inf")
    acc, t0 = {}, time.time()
    while seen < a.scenes:
        opt.zero_grad(set_to_none=True)
        done = 0
        while done < a.batch:
            item = next(loader)
            try:
                L, _, _ = scene_loss(model, item, a)
                if not torch.isfinite(L["total"]):
                    raise ValueError("non-finite loss")
                (L["total"] / a.batch).backward()
            except (ValueError, RuntimeError) as exc:
                failed += 1
                if "out of memory" in str(exc):
                    torch.cuda.empty_cache()
                continue
            for k, v in L.items():
                acc[k] = acc.get(k, 0.0) + float(v)
            done += 1
            seen += 1
        gn = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            failed += a.batch
        sched.step()
        if seen % 200 < a.batch:
            log = {f"train/{k}": v / 200 for k, v in acc.items()}
            log.update({"train/failed": failed, "lr": sched.get_last_lr()[0], "scenes_per_s": 200 / (time.time() - t0)})
            print(f"{seen:6d} " + " ".join(f"{k.split('/')[-1]}={v:.3f}" for k, v in log.items()), flush=True)
            if run:
                run.log(log, step=seen)
            acc, t0 = {}, time.time()
        if seen % a.val_every < a.batch or seen >= a.scenes:
            head.eval()
            table = predict(model, val, val.tiles[:a.val_tiles])
            head.train()
            log = quick_metrics(val, table)
            print(f"{seen:6d} VAL " + json.dumps({k: round(v, 4) for k, v in log.items()}), flush=True)
            if run:
                run.log(log, step=seen)
            state = dict(head=head.state_dict(), metadata=meta, seen=seen, metrics=log, args=vars(a))
            torch.save(state, out_dir / "last.pt")
            if log["val/scatter_mean"] < best:
                best = log["val/scatter_mean"]
                torch.save(state, out_dir / "best.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
