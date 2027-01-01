"""Training script for JAISP Foundation v10 — standalone trainer.

Self-contained consolidation of the v7 training infrastructure, v8 random
cropping, v9 adversarial cross-instrument masking, and v10 Charbonnier-with-
core-L2 loss shaping. Imports only the standalone ``jaisp_foundation_v10``
and ``jaisp_dataset_v10`` modules — no inheritance chain, no older-version
dependencies.

V10 architecture and loss are baked into ``JAISPFoundationV10`` directly:
  - Symmetric concat fusion (``rubin_concat=True``).
  - Charbonnier per-pixel loss (sqrt(diff^2 + eps^2)) — sharp source cores
    without sacrificing noise robustness.
  - Optional core-L2 term on high-info pixels.

Sampling pipeline per training step:
  1. Spatially-consistent random crop across all bands (Rubin pixel coords).
  2. Phase B mixed-resolution split (or within-instrument Phase A as a fallback
     when ``cross_instrument_prob`` < 1 or the tile lacks Euclid).
  3. Adversarial drop: with prob ``p_adversarial`` mask 1-2 wavelength-adjacent
     within-instrument neighbours of the target.

Single-GPU::
    python train_jaisp_foundation_v10.py \\
        --rubin_dir  ../data/rubin_tiles_all \\
        --euclid_dir ../data/euclid_tiles_all \\
        --output_dir ./checkpoints/jaisp_v10 \\
        --fused_pixel_scale_arcsec 0.4 \\
        --crop_size_rubin 256 \\
        --p_adversarial 0.25 \\
        --loss_type charbonnier --charbonnier_eps 1e-3 \\
        --core_l2_weight 0.2 --core_info_threshold 0.5 \\
        --epochs 100 --lr 3e-4 --accum_steps 4

Multi-GPU::
    torchrun --nproc_per_node=2 train_jaisp_foundation_v10.py [...same args...]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import os
import random
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402
from torch.utils.data.distributed import DistributedSampler  # noqa: E402
from tqdm import tqdm  # noqa: E402

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from jaisp_foundation_v10 import (  # noqa: E402
    ALL_BANDS,
    JAISPFoundationV10,
    create_optimizer,
    create_scheduler,
    decompress_snr,
    set_stream_layout,
)
from jaisp_dataset_v10 import (  # noqa: E402
    JAISPDatasetV10,
    adversarial_drop,
    collate_v10,
    random_crop_sample,
    trim_to_common_footprint,
)

try:
    import wandb
except ImportError:
    wandb = None


# ============================================================
# Helpers
# ============================================================

def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    c = np.corrcoef(a.ravel(), b.ravel())
    return float(c[0, 1])


def info_weighted_mask(info: np.ndarray, top_frac: float = 0.10) -> np.ndarray:
    thresh = np.nanpercentile(info, (1.0 - top_frac) * 100.0)
    return info >= thresh


def available_band_pool(sample: dict) -> dict:
    pool = {}
    pool.update(sample.get("rubin", {}))
    pool.update(sample.get("euclid", {}))
    return pool


def short_band_name(band: str) -> str:
    return band.split("_", 1)[1]


@contextlib.contextmanager
def suppress_stdout(enabled: bool):
    if not enabled:
        yield
        return
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        yield


# ============================================================
# Within-instrument Phase A split (used when Euclid is unavailable
# or when the trainer randomly picks Phase A instead of Phase B).
# ============================================================

def _phase_a_within_rubin(sample: dict, rng: np.random.RandomState, n_targets: int) -> Optional[dict]:
    """Mask one Rubin band given the rest. Used when Euclid is unavailable."""
    rubin = sample.get("rubin", {})
    avail = list(rubin.keys())
    if len(avail) < n_targets + 1:
        return None
    order = rng.permutation(len(avail)).tolist()
    target_bands = [avail[order[i]] for i in range(n_targets)]
    context_bands = [avail[order[i]] for i in range(n_targets, len(avail))]
    return {
        "context_images": {b: rubin[b]["image"] for b in context_bands},
        "context_rms":    {b: rubin[b]["rms"] for b in context_bands},
        "targets": [
            {"band": b, "image": rubin[b]["image"], "rms": rubin[b]["rms"]}
            for b in target_bands
        ],
    }


def _phase_b_mixed(sample: dict, rng: np.random.RandomState, n_targets: int) -> Optional[dict]:
    """Pool Rubin + Euclid (each at native resolution); hold out n_targets bands."""
    if not sample.get("has_euclid"):
        return None
    rubin = sample["rubin"]
    euclid = sample.get("euclid", {})
    if not rubin or not euclid:
        return None
    pool = {**rubin, **euclid}
    avail = list(pool.keys())
    if len(avail) < n_targets + 1:
        return None
    order = rng.permutation(len(avail)).tolist()
    target_bands = [avail[order[i]] for i in range(n_targets)]
    context_bands = [avail[order[i]] for i in range(n_targets, len(avail))]
    return {
        "context_images": {b: pool[b]["image"] for b in context_bands},
        "context_rms":    {b: pool[b]["rms"] for b in context_bands},
        "targets": [
            {"band": b, "image": pool[b]["image"], "rms": pool[b]["rms"]}
            for b in target_bands
        ],
    }


# ============================================================
# Trainer
# ============================================================

class JAISPTrainerV10:
    """Standalone v10 trainer.

    Builds a ``JAISPFoundationV10`` directly with all v10 settings
    (``rubin_concat=True``, Charbonnier loss, core-L2 term). No legacy
    inheritance.
    """

    def __init__(
        self,
        rubin_dir: str,
        euclid_dir: str,
        euclid_dir_alt: Optional[str] = None,
        p_euclid_alt: float = 0.5,
        nisp_dir: Optional[str] = None,
        nisp_dir_alt: Optional[str] = None,
        band_loss_weight=(),
        band_clip=(),
        output_dir: str = "./checkpoints/jaisp_v10",
        # Architecture
        stem_ch: int = 64,
        hidden_ch: int = 256,
        blocks_per_stage: int = 2,
        transformer_depth: int = 4,
        transformer_heads: int = 8,
        fused_pixel_scale_arcsec: float = 0.4,
        # v10 loss-shaping
        loss_type: str = "charbonnier",
        charbonnier_eps: float = 1e-3,
        core_l2_weight: float = 0.2,
        core_info_threshold: float = 0.5,
        input_compression: str = "clamp",
        loss_weighting: str = "v10",
        sky_floor: float = 0.03,
        core_snr_threshold: float = 5.0,
        noise_aware: bool = False,
        flux_inputs: bool = False,
        obs_skip: bool = False,
        ap_loss_weight: float = 0.0,
        ap_loss_huber: float = 0.0,
        obs_skip_smooth=(),
        p_degrade: float = 0.0,
        degrade_max: float = 4.0,
        p_visible: float = 0.0,
        # Optimisation
        batch_size: int = 1,
        num_workers: int = 4,
        lr: float = 3e-4,
        weight_decay: float = 0.05,
        epochs: int = 100,
        warmup_epochs: int = 5,
        accum_steps: int = 4,
        grad_clip: float = 1.0,
        # Sampling
        n_targets_per_step: int = 1,
        crop_size_rubin: int = 256,
        cross_instrument_prob: float = 1.0,
        p_adversarial: float = 0.25,
        n_extra_max: int = 2,
        # Validation / logging
        val_fraction: float = 0.05,
        val_max_tiles: int = 50,
        vis_every_n_epochs: int = 2,
        wandb_project: str = "JAISP-Foundation-v10",
        wandb_name: str = None,
        # Misc
        seed: int = 42,
        split_seed: int = None,
        ddp_timeout_minutes: int = 120,
        checkpoint_every_n_epochs: int = 2,
        persistent_workers: bool = False,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        # --- distributed / device -------------------------------------
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.distributed = self.world_size > 1
        self.ddp_timeout_minutes = int(ddp_timeout_minutes)

        requested_device = torch.device(device)
        if self.distributed and not dist.is_initialized():
            backend = "nccl" if requested_device.type == "cuda" else "gloo"
            init_method = os.environ.get("DIST_INIT_METHOD")
            if init_method:
                dist.init_process_group(
                    backend=backend, init_method=init_method,
                    rank=self.rank, world_size=self.world_size,
                    timeout=timedelta(minutes=self.ddp_timeout_minutes),
                )
            else:
                dist.init_process_group(
                    backend=backend,
                    timeout=timedelta(minutes=self.ddp_timeout_minutes),
                )

        if requested_device.type == "cuda" and torch.cuda.is_available():
            if self.distributed:
                torch.cuda.set_device(self.local_rank)
                self.device = torch.device("cuda", self.local_rank)
            else:
                self.device = requested_device
        else:
            self.device = requested_device

        self.is_main_process = self.rank == 0
        self.output_dir = Path(output_dir)
        if self.is_main_process:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self._barrier()

        # --- knobs ----------------------------------------------------
        self.epochs = int(epochs)
        self.accum_steps = int(accum_steps)
        self.grad_clip = float(grad_clip)
        self.n_targets = int(n_targets_per_step)
        self.crop_size_rubin = int(crop_size_rubin)
        self.cross_instrument_prob = float(cross_instrument_prob)
        self.p_adversarial = float(p_adversarial)
        self.n_extra_max = int(n_extra_max)
        self.vis_every = int(vis_every_n_epochs)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.seed = int(seed)
        self.checkpoint_every_n_epochs = int(checkpoint_every_n_epochs)
        self.persistent_workers = bool(persistent_workers)

        self.use_amp = self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.rng = np.random.RandomState(self.seed)

        # --- datasets / loaders ---------------------------------------
        if self.is_main_process:
            print("Loading training dataset...")
        with suppress_stdout(not self.is_main_process):
            self.train_dataset = JAISPDatasetV10(
                rubin_dir=rubin_dir,
                euclid_dir=euclid_dir,
                augment=True,
                load_euclid=True,
                seed=self.seed,
                nisp_dir=nisp_dir,
            )
        if nisp_dir and euclid_dir_alt and not nisp_dir_alt:
            raise ValueError("--euclid_dir_alt with --nisp_dir also needs --nisp_dir_alt")
        if euclid_dir_alt:
            self.train_dataset.nisp_dir_alt = nisp_dir_alt
            self.train_dataset.euclid_dir_alt = euclid_dir_alt
            self.train_dataset.p_euclid_alt = float(p_euclid_alt)
            if self.is_main_process:
                print(f"Shallow-to-deep: {p_euclid_alt:.0%} of training samples take their Euclid "
                      f"context from {euclid_dir_alt} (targets stay on {euclid_dir})")
        # Validation must be deterministic and augmentation-free (always the primary euclid_dir).
        self.val_dataset = copy.deepcopy(self.train_dataset)
        self.val_dataset.augment = False
        self.val_dataset.rng = np.random.RandomState(self.seed)

        n_total = len(self.train_dataset)
        n_val = max(1, int(n_total * val_fraction))
        # split_seed fixes the train/val split independently of the training seed, so runs
        # with different seeds keep the same held-out tiles (default: split follows seed).
        split_rng = self.rng if split_seed is None else np.random.RandomState(int(split_seed))
        split_order = split_rng.permutation(n_total).tolist()
        self.val_indices = sorted(split_order[:n_val])
        self.train_indices = sorted(split_order[n_val:])
        self.train_loader, self.train_sampler = self._make_subset_loader(
            self.train_dataset, self.train_indices, shuffle=True, generator_seed=self.seed,
        )
        self.val_loader = self._make_subset_loader(
            self.val_dataset, self.val_indices, shuffle=False,
        )
        if self.is_main_process:
            print(f"  Train tiles: {len(self.train_indices)}, Val tiles: {n_val}")

        # --- model ----------------------------------------------------
        if self.is_main_process:
            print("Initializing JAISPFoundationV10...")
        # NISP from its own 0.3"/px tiles -> its own stream in the model
        stream_layout = "nisp_native" if nisp_dir else "mer"
        set_stream_layout(stream_layout)
        band_loss_weight = {k: float(v) for k, v in (a.split("=") for a in (band_loss_weight or ()))}
        with suppress_stdout(not self.is_main_process):
            base_model = JAISPFoundationV10(
                band_names=ALL_BANDS,
                stem_ch=stem_ch,
                hidden_ch=hidden_ch,
                blocks_per_stage=blocks_per_stage,
                transformer_depth=transformer_depth,
                transformer_heads=transformer_heads,
                fused_pixel_scale_arcsec=fused_pixel_scale_arcsec,
                rubin_concat=True,
                loss_type=loss_type,
                charbonnier_eps=charbonnier_eps,
                core_l2_weight=core_l2_weight,
                core_info_threshold=core_info_threshold,
                input_compression=input_compression,
                loss_weighting=loss_weighting,
                sky_floor=sky_floor,
                core_snr_threshold=core_snr_threshold,
                noise_aware=noise_aware,
                flux_inputs=flux_inputs,
                obs_skip=obs_skip,
                ap_loss_weight=ap_loss_weight,
                ap_loss_huber=ap_loss_huber,
                obs_skip_smooth=tuple(obs_skip_smooth or ()),
            ).to(self.device)
        base_model.band_loss_weight = dict(band_loss_weight)
        band_clip = {k: float(v) for k, v in (a.split("=") for a in (band_clip or ()))}
        base_model.set_band_clip(band_clip)
        if band_clip and self.is_main_process:
            print(f"  per-band clip: {band_clip}")
        if band_loss_weight and self.is_main_process:
            print(f"  fixed loss multipliers: {band_loss_weight}")
        self.p_degrade = float(p_degrade)
        self.degrade_max = float(degrade_max)
        self.p_visible = float(p_visible)
        if noise_aware or flux_inputs:
            # Reference noise per band = median rms over a sample of training tiles.
            # Stored as model buffers, so checkpoints carry it (a resume overwrites this).
            ref_rng = np.random.RandomState(self.seed + 7)
            pick = ref_rng.choice(self.train_indices, size=min(200, len(self.train_indices)), replace=False)
            acc = defaultdict(list)
            for i in pick:
                item = self.val_dataset[int(i)]
                for band, v in {**item["rubin"], **item["euclid"]}.items():
                    acc[band].append(float(v["rms"][:, ::4, ::4].median()))
            rms_ref = {b: float(np.median(v)) for b, v in acc.items()}
            base_model.set_rms_ref(rms_ref)
            if self.is_main_process:
                print("  rms_ref: " + ", ".join(f"{short_band_name(b)}={v:.4g}" for b, v in rms_ref.items()))
        if self.distributed:
            self.model = DDP(
                base_model,
                device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                find_unused_parameters=True,
            )
        else:
            self.model = base_model

        self.optimizer = create_optimizer(self.model, lr=lr, weight_decay=weight_decay)
        self.scheduler = create_scheduler(self.optimizer, warmup_epochs, epochs)

        # --- wandb ----------------------------------------------------
        wandb_mode = (os.environ.get("WANDB_MODE") or "").strip().lower()
        wandb_disabled = (os.environ.get("WANDB_DISABLED") or "").strip().lower() in {"1", "true", "yes"}
        self.use_wandb = (
            wandb is not None and self.is_main_process
            and not wandb_disabled and wandb_mode != "disabled"
        )
        if self.use_wandb:
            wandb_kwargs = dict(
                project=wandb_project,
                name=wandb_name or f"v10_h{hidden_ch}_d{transformer_depth}_l2{core_l2_weight}",
                config={
                    "stem_ch": stem_ch, "hidden_ch": hidden_ch,
                    "blocks_per_stage": blocks_per_stage,
                    "transformer_depth": transformer_depth,
                    "transformer_heads": transformer_heads,
                    "fused_pixel_scale_arcsec": fused_pixel_scale_arcsec,
                    "loss_type": loss_type,
                    "charbonnier_eps": charbonnier_eps,
                    "core_l2_weight": core_l2_weight,
                    "core_info_threshold": core_info_threshold,
            "input_compression": input_compression,
                    "loss_weighting": loss_weighting, "sky_floor": sky_floor,
                    "core_snr_threshold": core_snr_threshold,
                    "noise_aware": bool(noise_aware), "flux_inputs": bool(flux_inputs), "obs_skip": bool(obs_skip), "ap_loss_weight": ap_loss_weight, "ap_loss_huber": ap_loss_huber, "obs_skip_smooth": list(obs_skip_smooth or ()),
                    "p_degrade": p_degrade, "degrade_max": degrade_max, "p_visible": p_visible,
                    "euclid_dir_alt": euclid_dir_alt, "p_euclid_alt": p_euclid_alt,
                    "nisp_dir": nisp_dir, "nisp_dir_alt": nisp_dir_alt,
                    "stream_layout": stream_layout, "band_loss_weight": band_loss_weight, "band_clip": band_clip,
                    "lr": lr, "weight_decay": weight_decay,
                    "epochs": epochs, "warmup_epochs": warmup_epochs,
                    "accum_steps": accum_steps,
                    "n_targets": n_targets_per_step,
                    "crop_size_rubin": crop_size_rubin,
                    "cross_instrument_prob": cross_instrument_prob,
                    "p_adversarial": p_adversarial,
                    "n_extra_max": n_extra_max,
                    "train_tiles": len(self.train_indices),
                    "val_tiles": n_val,
                    "seed": self.seed,
                },
            )
            if wandb_mode:
                wandb_kwargs["mode"] = wandb_mode
            wandb.init(**wandb_kwargs)
            wandb.define_metric("global_step")
            wandb.define_metric("epoch")
            wandb.define_metric("train/loss", step_metric="global_step")
            wandb.define_metric("lr", step_metric="global_step")
            wandb.define_metric("train/epoch_loss", step_metric="epoch")
            wandb.define_metric("train/band_*", step_metric="epoch")
            wandb.define_metric("val/*", step_metric="epoch")
            wandb.define_metric("vis/*", step_metric="epoch")

        # Config dict saved into checkpoints — load_foundation reads these
        # markers to detect v10 (loss_type='charbonnier', core_l2_weight>0,
        # rubin_concat=True).
        self.config = {
            "band_names": ALL_BANDS,
            "stem_ch": stem_ch,
            "hidden_ch": hidden_ch,
            "blocks_per_stage": blocks_per_stage,
            "transformer_depth": transformer_depth,
            "transformer_heads": transformer_heads,
            "fused_pixel_scale_arcsec": fused_pixel_scale_arcsec,
            "rubin_concat": True,
            "loss_type": loss_type,
            "charbonnier_eps": charbonnier_eps,
            "core_l2_weight": core_l2_weight,
            "core_info_threshold": core_info_threshold,
            "p_adversarial": p_adversarial,
            "n_extra_max": n_extra_max,
            "crop_size_rubin": crop_size_rubin,
            "seed": self.seed,
        }
        self.config.update({
            "loss_weighting": loss_weighting,
            "sky_floor": sky_floor,
            "core_snr_threshold": core_snr_threshold,
            "noise_aware": bool(noise_aware),
            "flux_inputs": bool(flux_inputs),
            "obs_skip": bool(obs_skip),
            "ap_loss_weight": float(ap_loss_weight),
            "ap_loss_huber": float(ap_loss_huber),
            "obs_skip_smooth": list(obs_skip_smooth or ()),
            "stream_layout": stream_layout,
            "band_loss_weight": band_loss_weight,
            "band_clip": band_clip,
        })
        self.val_max_tiles = int(val_max_tiles)
        self.val_metrics = {}
        self.best_val_loss = float("inf")
        self.global_step = 0

    # --- DataLoader plumbing -----------------------------------------

    def _worker_init_fn(self, worker_id: int) -> None:
        base_seed = self.seed + 1000 * self.rank + worker_id
        random.seed(base_seed)
        np.random.seed(base_seed)
        torch.manual_seed(base_seed)
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            return
        dataset = worker_info.dataset
        base_dataset = getattr(dataset, "dataset", dataset)
        if hasattr(base_dataset, "rng"):
            base_dataset.rng = np.random.RandomState(base_seed)

    def _make_subset_loader(self, dataset, indices, shuffle: bool, generator_seed: int = None):
        subset = Subset(dataset, list(indices))
        generator = None
        sampler = None
        if self.distributed and shuffle:
            sampler = DistributedSampler(
                subset, num_replicas=self.world_size, rank=self.rank,
                shuffle=True,
                seed=int(generator_seed if generator_seed is not None else self.seed),
                drop_last=False,
            )
        elif shuffle:
            generator = torch.Generator()
            generator.manual_seed(int(generator_seed if generator_seed is not None else self.seed))
        use_persistent = self.num_workers > 0 and self.persistent_workers
        loader = DataLoader(
            subset,
            batch_size=self.batch_size,
            shuffle=(shuffle and sampler is None),
            num_workers=self.num_workers,
            pin_memory=(self.device.type == "cuda"),
            persistent_workers=use_persistent,
            prefetch_factor=2 if self.num_workers > 0 else None,
            drop_last=False,
            collate_fn=collate_v10,
            generator=generator,
            sampler=sampler,
            worker_init_fn=self._worker_init_fn,
        )
        if shuffle:
            return loader, sampler
        return loader

    # --- distributed helpers -----------------------------------------

    def _raw_model(self):
        return self.model.module if isinstance(self.model, DDP) else self.model

    def _barrier(self) -> None:
        if not self.distributed or not dist.is_initialized():
            return
        if self.device.type == "cuda":
            dist.barrier(device_ids=[self.local_rank])
        else:
            dist.barrier()

    def _reduce_mean_scalar(self, value: float) -> float:
        if not self.distributed:
            return float(value)
        tensor = torch.tensor(float(value), device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= self.world_size
        return float(tensor.item())

    def _reduce_mean_stats(self, total: float, count: int) -> float:
        total_t = torch.tensor(float(total), device=self.device)
        count_t = torch.tensor(float(count), device=self.device)
        if self.distributed:
            dist.all_reduce(total_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(count_t, op=dist.ReduceOp.SUM)
        denom = max(float(count_t.item()), 1.0)
        return float(total_t.item() / denom)

    def _reduce_band_losses(self, band_losses: dict) -> dict:
        reduced = {}
        for band in ALL_BANDS:
            values = band_losses.get(band, [])
            total = float(np.sum(values)) if values else 0.0
            count = len(values)
            total_t = torch.tensor(total, device=self.device)
            count_t = torch.tensor(float(count), device=self.device)
            if self.distributed:
                dist.all_reduce(total_t, op=dist.ReduceOp.SUM)
                dist.all_reduce(count_t, op=dist.ReduceOp.SUM)
            if count_t.item() > 0:
                reduced[band] = float(total_t.item() / count_t.item())
        return reduced

    def _broadcast_scalar(self, value: float) -> float:
        if not self.distributed:
            return float(value)
        tensor = torch.tensor(float(value), device=self.device)
        dist.broadcast(tensor, src=0)
        return float(tensor.item())

    # --- batch preparation -------------------------------------------

    def _prepare_batch(
        self,
        sample: dict,
        rng: np.random.RandomState,
        force_phase_b: bool = False,
        train: bool = False,
    ) -> Optional[dict]:
        """Random crop → Phase-B (cross-instrument) split → adversarial drop.

        Falls back to within-Rubin Phase A when the tile lacks Euclid coverage
        or when ``cross_instrument_prob`` randomly selects Phase A.
        """
        if self.crop_size_rubin > 0:
            sample = random_crop_sample(sample, self.crop_size_rubin, rng)

        use_phase_b = (
            sample.get("has_euclid", False)
            and (
                force_phase_b
                or (self.cross_instrument_prob > 0.0 and rng.random() < self.cross_instrument_prob)
            )
        )
        if use_phase_b:
            split = _phase_b_mixed(sample, rng, n_targets=self.n_targets)
            if split is not None and self.p_adversarial > 0.0:
                split = adversarial_drop(
                    split, rng,
                    p_adversarial=self.p_adversarial,
                    n_extra_max=self.n_extra_max,
                )
        else:
            split = _phase_a_within_rubin(sample, rng, n_targets=self.n_targets)
        if split is None:
            return None

        ctx_img = {b: v.unsqueeze(0).to(self.device) for b, v in split["context_images"].items()}
        ctx_rms = {b: v.unsqueeze(0).to(self.device) for b, v in split["context_rms"].items()}
        if train:
            self._shallow_context(sample, split, ctx_img, ctx_rms, rng)
        targets = [
            {
                "band": t["band"],
                "image": t["image"].unsqueeze(0).to(self.device),
                "rms": t["rms"].unsqueeze(0).to(self.device),
            }
            for t in split["targets"]
        ]
        return {"ctx_img": ctx_img, "ctx_rms": ctx_rms, "targets": targets}

    def _shallow_context(self, sample, split, ctx_img, ctx_rms, rng) -> None:
        """Shallow-to-deep training: make the context shallower than the targets.

        Targets are never touched (they stay at the full depth of the primary
        tiles). The context is degraded in place, three ways:
          * real pairs: Euclid context bands are replaced by the paired shallower
            tile when the dataset supplied one (``euclid_ctx``);
          * synthetic: each context band, with prob ``p_degrade``, gets Gaussian
            noise added so that its rms grows by a factor drawn log-uniformly in
            [1, degrade_max], and its rms map is scaled to match;
          * visible target: with prob ``p_visible`` the target band itself joins
            the context in a degraded form (paired shallow tile, or synthetic
            noise of at least 1.5x), so the model also learns to denoise a band
            it can see, not only to predict a hidden one.
        """
        def add_noise(img, rms, f):
            return img + torch.randn_like(img) * rms * float(np.sqrt(f * f - 1.0)), rms * f

        shallow = sample.get("euclid_ctx") or {}
        for b in list(ctx_img):
            if b in shallow:
                ctx_img[b] = shallow[b]["image"].unsqueeze(0).to(self.device)
                ctx_rms[b] = shallow[b]["rms"].unsqueeze(0).to(self.device)
        if self.p_degrade > 0.0:
            for b in list(ctx_img):
                if rng.random() < self.p_degrade:
                    f = float(np.exp(rng.uniform(0.0, np.log(self.degrade_max))))
                    if f > 1.01:
                        ctx_img[b], ctx_rms[b] = add_noise(ctx_img[b], ctx_rms[b], f)
        if self.p_visible > 0.0 and rng.random() < self.p_visible:
            for t in split["targets"]:
                b = t["band"]
                if b in ctx_img:
                    continue
                if b in shallow:
                    ctx_img[b] = shallow[b]["image"].unsqueeze(0).to(self.device)
                    ctx_rms[b] = shallow[b]["rms"].unsqueeze(0).to(self.device)
                else:
                    f = float(np.exp(rng.uniform(np.log(1.5), np.log(max(self.degrade_max, 1.6)))))
                    ctx_img[b], ctx_rms[b] = add_noise(
                        t["image"].unsqueeze(0).to(self.device), t["rms"].unsqueeze(0).to(self.device), f)

    # --- training loop -----------------------------------------------

    def _train_epoch(self, epoch: int) -> dict:
        self.model.train()
        epoch_loss_total = 0.0
        band_losses = defaultdict(list)
        band_norm_losses = defaultdict(list)
        n_steps = 0

        self.optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        microbatch_loss_sum = 0.0
        microbatch_count = 0

        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.epochs}",
            leave=False,
            disable=not self.is_main_process,
        )
        for sample_list in pbar:
            for sample in sample_list:
                batch = self._prepare_batch(sample, self.rng, train=True)
                if batch is None:
                    continue

                step_loss_val = 0.0
                n_tgts = len(batch["targets"])
                for tgt in batch["targets"]:
                    with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                        out = self.model(
                            batch["ctx_img"], batch["ctx_rms"],
                            tgt["band"], tgt["image"], tgt["rms"],
                        )
                    (out["loss"] / (n_tgts * self.accum_steps)).backward()
                    loss_scalar = float(out["loss"].detach())
                    step_loss_val += loss_scalar
                    band_losses[tgt["band"]].append(loss_scalar)
                    if "pixel_loss_norm" in out:
                        band_norm_losses[tgt["band"]].append(float(out["pixel_loss_norm"].detach()))

                step_loss_val /= n_tgts
                accum_count += 1
                microbatch_count += 1
                microbatch_loss_sum += step_loss_val

                if accum_count >= self.accum_steps:
                    if self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    accum_count = 0
                    self.global_step += 1
                    n_steps += 1

                    loss_val = microbatch_loss_sum / max(1, microbatch_count)
                    loss_val = self._reduce_mean_scalar(loss_val)
                    epoch_loss_total += loss_val
                    microbatch_loss_sum = 0.0
                    microbatch_count = 0

                    if self.use_wandb:
                        wandb.log({
                            "train/loss": loss_val,
                            "global_step": self.global_step,
                            "lr": self.optimizer.param_groups[0]["lr"],
                        })
                    pbar.set_postfix(loss=f"{loss_val:.4f}")

        # Flush any remaining accumulation steps at end of epoch.
        if accum_count > 0:
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1
            n_steps += 1
            loss_val = microbatch_loss_sum / max(1, microbatch_count)
            loss_val = self._reduce_mean_scalar(loss_val)
            epoch_loss_total += loss_val
            if self.use_wandb:
                wandb.log({
                    "train/loss": loss_val,
                    "global_step": self.global_step,
                    "lr": self.optimizer.param_groups[0]["lr"],
                })

        if n_steps == 0:
            # every sample was skipped (e.g. no tile could be read); never report this as loss 0
            raise RuntimeError("no optimizer step was taken this epoch: every training sample was skipped")
        avg_loss = self._reduce_mean_stats(epoch_loss_total, n_steps)
        per_band = self._reduce_band_losses(band_losses)
        per_band_norm = self._reduce_band_losses(band_norm_losses) if band_norm_losses else {}
        return {"loss": avg_loss, "per_band": per_band, "per_band_norm": per_band_norm}

    # --- stratified diagnostics (nb23 clamp lesson: averages hide regimes) ---

    SNR_BIN_EDGES = (2.0, 10.0, 50.0, 100.0, 500.0)

    @torch.no_grad()
    def _accumulate_diagnostics(self, diag, eval_model, tgt, out) -> None:
        """Input audit + reconstruction error stratified by raw per-pixel S/N,
        in compressed space (the objective) and raw space (the science)."""
        if diag.get("_warned"):
            return
        mode = getattr(eval_model, "input_compression", "clamp")
        img = tgt["image"].float(); rms = tgt["rms"].float()
        snr_raw = (img / (rms + 1e-10)).flatten()
        pred = out["pred"].float().flatten()
        tnorm = out["target_norm"].float().flatten()
        ok = torch.isfinite(snr_raw) & torch.isfinite(pred) & torch.isfinite(tnorm)
        snr_raw, pred, tnorm = snr_raw[ok], pred[ok], tnorm[ok]
        if snr_raw.numel() == 0:
            return
        diag["frac"].append((float((snr_raw > 100.0).float().mean()),
                             float((snr_raw > 50.0).float().mean())))
        if len(diag["hist"]) < 20:
            from jaisp_foundation_v10 import compress_snr
            idx = torch.randint(0, snr_raw.numel(), (min(20000, snr_raw.numel()),),
                                device=snr_raw.device)
            diag["hist"].append(compress_snr(snr_raw[idx], mode).cpu().numpy())
        err_c = (pred - tnorm).abs()
        err_r = (decompress_snr(pred, mode) - snr_raw).abs()
        edges = (-float("inf"),) + self.SNR_BIN_EDGES + (float("inf"),)
        for i in range(len(edges) - 1):
            m = (snr_raw > edges[i]) & (snr_raw <= edges[i + 1])
            if m.any():
                key = f"snr_{edges[i]:g}_{edges[i+1]:g}"
                c, r, n = diag["bins"].setdefault(key, [0.0, 0.0, 0])
                diag["bins"][key] = [c + float(err_c[m].sum()),
                                     r + float(err_r[m].sum()), n + int(m.sum())]
        loss_val = float(out["loss"])
        if len(diag["worst"]) < 6 or loss_val > diag["worst"][-1][0]:
            t2 = out["target_norm"][0, 0].float().cpu().numpy()
            p2 = out["pred"][0, 0].float().cpu().numpy()
            cy, cx = np.unravel_index(np.nanargmax(t2), t2.shape)
            h = 32
            sl = (slice(max(0, cy - h), cy + h), slice(max(0, cx - h), cx + h))
            diag["worst"].append((loss_val, t2[sl].copy(), p2[sl].copy()))
            diag["worst"].sort(key=lambda w: -w[0])
            diag["worst"] = diag["worst"][:6]

    def _log_diagnostics(self, diag) -> None:
        if not self.use_wandb or not diag.get("bins"):
            return
        log_d = {}
        if diag["frac"]:
            fr = np.array(diag["frac"])
            log_d["diag/frac_pixels_snr_gt100"] = float(fr[:, 0].mean())
            log_d["diag/frac_pixels_snr_gt50"] = float(fr[:, 1].mean())
        if diag["hist"]:
            log_d["diag/stem_input_hist"] = wandb.Histogram(
                np.concatenate(diag["hist"]), num_bins=128)
        for key, (c, r, n) in diag["bins"].items():
            if n > 0:
                log_d[f"diag/recon_err_compressed_{key}"] = c / n
                log_d[f"diag/recon_err_rawspace_{key}"] = r / n
        if diag["worst"]:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(2, len(diag["worst"]),
                                     figsize=(2.2 * len(diag["worst"]), 4.6))
            if len(diag["worst"]) == 1:
                axes = axes.reshape(2, 1)
            for k, (lv, t2, p2) in enumerate(diag["worst"]):
                vmax = np.nanpercentile(t2, 99.5)
                for row, arr in ((0, t2), (1, p2)):
                    axes[row, k].imshow(arr, origin="lower", cmap="gray_r",
                                        vmin=-3, vmax=max(vmax, 5))
                    axes[row, k].set_xticks([]); axes[row, k].set_yticks([])
                axes[0, k].set_title(f"loss {lv:.0f}", fontsize=8)
            axes[0, 0].set_ylabel("truth"); axes[1, 0].set_ylabel("pred")
            plt.tight_layout()
            log_d["diag/worst_val_reconstructions"] = wandb.Image(fig)
            plt.close(fig)
        wandb.log(log_d)

    # --- validation ---------------------------------------------------

    @torch.no_grad()
    def _validate(self) -> float:
        if not self.is_main_process:
            return float("nan")
        self.model.eval()
        eval_model = self._raw_model()
        eval_model.eval()
        val_losses = []
        diag = {"hist": [], "bins": {}, "worst": [], "frac": []}
        val_rng = np.random.RandomState(0)
        n_seen = 0
        max_tiles = self.val_max_tiles if self.val_max_tiles > 0 else len(self.val_indices)
        # Unit-free source metric, independent of the loss definition: RMS error
        # over RMS signal on target pixels with S/N > 5, pooled over tiles.
        src_err = defaultdict(float)
        src_sig = defaultdict(float)
        for sample_list in self.val_loader:
            for sample in sample_list:
                if n_seen >= max_tiles:
                    break
                batch = self._prepare_batch(sample, val_rng, force_phase_b=sample.get("has_euclid", False))
                if batch is None:
                    continue
                for tgt in batch["targets"]:
                    with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                        out = eval_model(
                            batch["ctx_img"], batch["ctx_rms"],
                            tgt["band"], tgt["image"], tgt["rms"],
                        )
                    val_losses.append(float(out["loss"]))
                    tn = out["target_norm"].float()
                    src = tn > 5.0
                    if src.any():
                        src_err[tgt["band"]] += float(((out["pred"].float() - tn)[src] ** 2).sum())
                        src_sig[tgt["band"]] += float((tn[src] ** 2).sum())
                    try:
                        self._accumulate_diagnostics(diag, eval_model, tgt, out)
                    except Exception as exc:
                        if not diag.get("_warned"):
                            print(f"[diag] disabled after error: {exc}")
                            diag["_warned"] = True
                n_seen += 1
            if n_seen >= max_tiles:
                break
        self.val_metrics = {
            f"val/src_err_frac_{b}": float(np.sqrt(src_err[b] / src_sig[b]))
            for b in src_err if src_sig[b] > 0
        }
        if self.val_metrics:
            # mean over bands so no single band (or bright star) sets the number
            self.val_metrics["val/src_err_frac"] = float(np.mean(list(self.val_metrics.values())))
        try:
            self._log_diagnostics(diag)
        except Exception as exc:
            print(f"[diag] logging failed: {exc}")
        return float(np.mean(val_losses)) if val_losses else float("inf")

    # --- visualization ------------------------------------------------

    @torch.no_grad()
    def _visualize(self, epoch: int) -> None:
        if not self.use_wandb or not self.is_main_process:
            return
        self.model.eval()
        eval_model = self._raw_model()
        eval_model.eval()
        raw_sample = None
        pool = None
        for tile_idx in self.val_indices[:25]:
            candidate = trim_to_common_footprint(self.val_dataset[tile_idx])
            candidate_pool = available_band_pool(candidate)
            if len(candidate_pool) < 2:
                continue
            if pool is None or len(candidate_pool) > len(pool):
                raw_sample = candidate
                pool = candidate_pool
            if pool is not None and len(pool) == len(ALL_BANDS):
                break
        if raw_sample is None or pool is None:
            return

        ordered_bands = [b for b in ALL_BANDS if b in pool]
        vis_rng = np.random.RandomState(epoch + 123)
        panel_data = []
        scatter_truth_all, scatter_pred_all = [], []
        pearsons, maes, std_ratios = [], [], []
        log_dict = {"epoch": epoch + 1}
        fused_hw_summary = None

        for target_band in ordered_bands:
            context_bands = [b for b in ordered_bands if b != target_band]
            if not context_bands:
                continue
            ctx_img = {b: pool[b]["image"].unsqueeze(0).to(self.device) for b in context_bands}
            ctx_rms = {b: pool[b]["rms"].unsqueeze(0).to(self.device) for b in context_bands}
            tgt_img = pool[target_band]["image"].unsqueeze(0).to(self.device)
            tgt_rms = pool[target_band]["rms"].unsqueeze(0).to(self.device)

            with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                out = eval_model(ctx_img, ctx_rms, target_band, tgt_img, tgt_rms)

            truth = out["target_norm"][0, 0].float().cpu().numpy()
            pred = out["pred"][0, 0].float().cpu().numpy()
            resid = pred - truth
            info = out["info_weights"][0, 0].float().cpu().numpy()
            fused_hw_summary = out["fused_hw"]

            bright = info_weighted_mask(info, top_frac=0.10)
            corr = mae = std_ratio = float("nan")
            if bright.sum() > 10:
                t_bright = truth[bright]
                p_bright = pred[bright]
                corr = pearson_r(t_bright, p_bright)
                mae = float(np.mean(np.abs(p_bright - t_bright)))
                std_ratio = float(np.std(p_bright) / max(np.std(t_bright), 1e-6))
                pearsons.append(corr)
                maes.append(mae)
                std_ratios.append(std_ratio)
                n = min(2000, len(t_bright))
                idx = vis_rng.choice(len(t_bright), n, replace=False)
                scatter_truth_all.append(t_bright[idx])
                scatter_pred_all.append(p_bright[idx])

            panel_data.append({
                "band": target_band, "truth": truth, "pred": pred,
                "resid": resid, "info": info,
                "corr": corr, "mae": mae, "std_ratio": std_ratio,
            })
            log_dict[f"vis/band_{target_band}_pearson_r_bright"] = corr
            log_dict[f"vis/band_{target_band}_mae_bright"] = mae
            log_dict[f"vis/band_{target_band}_std_ratio_bright"] = std_ratio

        if panel_data:
            n_cols = len(panel_data)
            fig, axes = plt.subplots(4, n_cols, figsize=(3.2 * n_cols, 11), squeeze=False)
            row_labels = ["Truth (noise units)", "Prediction", "Residual", "Info weights"]
            for col, panel in enumerate(panel_data):
                truth = panel["truth"]; pred = panel["pred"]
                resid = panel["resid"]; info = panel["info"]
                lo = float(np.nanpercentile(truth, 1))
                hi = float(np.nanpercentile(truth, 99))
                lim = max(float(np.nanpercentile(np.abs(resid), 99)), 1e-3)
                info_hi = max(float(np.nanpercentile(info, 99.5)), float(info.max()), 1e-6)
                arrays = [truth, pred, resid, info]
                cmaps = ["gray", "gray", "RdBu_r", "inferno"]
                vranges = [(lo, hi), (lo, hi), (-lim, lim), (0.0, info_hi)]
                title = short_band_name(panel["band"])
                if np.isfinite(panel["corr"]):
                    title = (
                        f"{title}\n"
                        f"r={panel['corr']:.2f}  mae={panel['mae']:.2f}  std={panel['std_ratio']:.2f}"
                    )
                for row, (arr, cmap, vr) in enumerate(zip(arrays, cmaps, vranges)):
                    ax = axes[row, col]
                    ax.imshow(arr, origin="lower", cmap=cmap, vmin=vr[0], vmax=vr[1])
                    ax.axis("off")
                    if col == 0:
                        ax.set_ylabel(row_labels[row], fontsize=9)
                    if row == 0:
                        ax.set_title(title, fontsize=10, pad=4)
            tile_id = raw_sample.get("tile_id", "unknown")
            fused_txt = fused_hw_summary if fused_hw_summary is not None else "?"
            fig.suptitle(
                f"v10 reconstruction diagnostics | tile={tile_id} | bands={len(panel_data)} | fused={fused_txt}",
                fontsize=12, y=0.995,
            )
            plt.tight_layout(rect=(0, 0, 1, 0.97))
            log_dict["vis/all_band_grid"] = wandb.Image(fig)
            plt.close(fig)

        if scatter_truth_all:
            t_cat = np.concatenate(scatter_truth_all)
            p_cat = np.concatenate(scatter_pred_all)
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.hexbin(t_cat, p_cat, gridsize=60, cmap="viridis", mincnt=1)
            lim = max(float(np.abs(t_cat).max()), float(np.abs(p_cat).max()))
            lim = min(lim, 30.0)
            ax.plot([-lim, lim], [-lim, lim], "r--", lw=1)
            pooled_r = pearson_r(t_cat, p_cat)
            ax.set_xlabel("Truth (noise units)")
            ax.set_ylabel("Prediction (noise units)")
            ax.set_title(f"Bright-pixel pred vs truth | pooled r = {pooled_r:.3f}")
            plt.tight_layout()
            log_dict["vis/scatter_pred_vs_truth"] = wandb.Image(fig)
            log_dict["vis/pearson_r_all"] = pooled_r
            plt.close(fig)

        if pearsons:
            log_dict["vis/pearson_r_mean"] = float(np.nanmean(pearsons))
        if maes:
            log_dict["vis/mae_bright_mean"] = float(np.nanmean(maes))
        if std_ratios:
            log_dict["vis/std_ratio_bright_mean"] = float(np.nanmean(std_ratios))

        wandb.log(log_dict)

    # --- checkpointing ------------------------------------------------

    def _save_checkpoint(self, epoch: int, tag: str = "latest") -> None:
        if not self.is_main_process:
            return
        ckpt = {
            "epoch": epoch,
            "model": self._raw_model().state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "global_step": self.global_step,
            "config": self.config,
            "train_indices": list(self.train_indices),
            "val_indices": list(self.val_indices),
            "rng_state": self.rng.get_state(),
            "python_random_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(ckpt, self.output_dir / f"checkpoint_{tag}.pt")

    def load_checkpoint(self, path: str, weights_only: bool = False) -> int:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        # a warm start may add new modules (e.g. the obs_skip gate heads)
        missing, unexpected = self._raw_model().load_state_dict(ckpt["model"], strict=not weights_only)
        if missing or unexpected:
            print(f"  warm start: missing {list(missing)}  unexpected {list(unexpected)}")
        # Weights-only resume = warm-start a NEW training run from the loaded
        # weights: don't inherit the prior best_val_loss / step counter / epoch.
        if weights_only:
            self.best_val_loss = float("inf")
            self.global_step = 0
        else:
            self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
            self.global_step = ckpt.get("global_step", 0)
        if "train_indices" in ckpt and "val_indices" in ckpt:
            self.train_indices = list(ckpt["train_indices"])
            self.val_indices = list(ckpt["val_indices"])
            self.train_loader, self.train_sampler = self._make_subset_loader(
                self.train_dataset, self.train_indices, shuffle=True, generator_seed=self.seed,
            )
            self.val_loader = self._make_subset_loader(
                self.val_dataset, self.val_indices, shuffle=False,
            )
        if not weights_only:
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.scheduler.load_state_dict(ckpt["scheduler"])
            if "rng_state" in ckpt:
                self.rng.set_state(ckpt["rng_state"])
            if "python_random_state" in ckpt:
                random.setstate(ckpt["python_random_state"])
            if "torch_rng_state" in ckpt:
                # map_location moves these CPU ByteTensors to the GPU; the RNG
                # setters only accept CPU ByteTensors.
                torch.set_rng_state(ckpt["torch_rng_state"].cpu())
            if torch.cuda.is_available() and ckpt.get("cuda_rng_state_all") is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state_all"]])
        if weights_only:
            return -1
        return int(ckpt["epoch"])

    # --- top-level train loop ----------------------------------------

    def train(self, resume_from: str = None, resume_weights_only: bool = False) -> None:
        start_epoch = 0
        if resume_from:
            start_epoch = self.load_checkpoint(resume_from, weights_only=resume_weights_only) + 1
            if self.is_main_process:
                mode = "weights-only" if resume_weights_only else "full-state"
                print(f"Resumed from {resume_from} (epoch {start_epoch}, mode={mode})")

        for epoch in range(start_epoch, self.epochs):
            train_metrics = self._train_epoch(epoch)
            self.scheduler.step()
            self._barrier()

            is_best = False
            if self.is_main_process:
                val_loss = self._validate()
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                    self._save_checkpoint(epoch, "best")
                if self.use_wandb:
                    log_dict = {
                        "epoch": epoch + 1,
                        "train/epoch_loss": train_metrics["loss"],
                        "val/loss": val_loss,
                        "val/best_loss": self.best_val_loss,
                    }
                    log_dict.update(self.val_metrics)
                    for band, loss in train_metrics["per_band"].items():
                        log_dict[f"train/band_{band}"] = loss
                    for band, loss in train_metrics.get("per_band_norm", {}).items():
                        log_dict[f"train/band_{band}_norm"] = loss
                    wandb.log(log_dict)
                print(
                    f"Epoch {epoch+1:3d}/{self.epochs} | "
                    f"train {train_metrics['loss']:.4f} | "
                    f"val {val_loss:.4f}{'*' if is_best else ''}"
                    f" | src_err {self.val_metrics.get('val/src_err_frac', float('nan')):.4f}"
                )
                if self.checkpoint_every_n_epochs > 0 and (epoch + 1) % self.checkpoint_every_n_epochs == 0:
                    self._save_checkpoint(epoch, "latest")
                if (epoch + 1) % self.vis_every == 0 or epoch == 0:
                    self._visualize(epoch)
            else:
                val_loss = 0.0

            self.best_val_loss = self._broadcast_scalar(
                self.best_val_loss if self.is_main_process else 0.0
            )
            self._barrier()

        self._save_checkpoint(self.epochs - 1, "final")
        if self.use_wandb:
            wandb.finish()
        if self.is_main_process:
            print(f"Training complete. Best val loss: {self.best_val_loss:.4f}")
        if self.distributed and dist.is_initialized():
            dist.destroy_process_group()


# ============================================================
# CLI
# ============================================================

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train JAISP Foundation v10 (standalone trainer: "
                    "concat fusion + adversarial masking + Charbonnier + core-L2)."
    )
    p.add_argument("--rubin_dir", required=True)
    p.add_argument("--euclid_dir", required=True)
    p.add_argument("--euclid_dir_alt", default=None,
                   help="second Euclid tile set (same Rubin tiles, other depth) mixed into training")
    p.add_argument("--p_euclid_alt", type=float, default=0.5)
    p.add_argument("--nisp_dir", default=None,
                   help="NISP Y/J/H tiles at 0.3 arcsec/px on the Rubin grid (<tile>_nisp.npz); "
                        "VIS stays on --euclid_dir and NISP becomes its own stream")
    p.add_argument("--nisp_dir_alt", default=None,
                   help="paired shallower NISP tiles, used together with --euclid_dir_alt")
    p.add_argument("--band_loss_weight", nargs="*", default=[],
                   help="fixed per-band loss multipliers, e.g. euclid_Y=0.77, replacing the band's "
                        "mean rms (which depends on the tile units) in the v10 loss weighting")
    p.add_argument("--band_clip", nargs="*", default=[],
                   help="per-band upper clip of inputs and targets in sky sigma per pixel "
                        "(default 100), e.g. euclid_Y=300 for native 0.3 arcsec NISP pixels")
    p.add_argument("--output_dir", default="./checkpoints/jaisp_v10")
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--resume_weights_only", action="store_true",
        help="Resume model weights and split metadata, but reinit optimizer/scheduler/RNG.",
    )
    # Architecture
    p.add_argument("--stem_ch", type=int, default=64)
    p.add_argument("--hidden_ch", type=int, default=256)
    p.add_argument("--blocks_per_stage", type=int, default=2)
    p.add_argument("--transformer_depth", type=int, default=4)
    p.add_argument("--transformer_heads", type=int, default=8)
    p.add_argument("--fused_pixel_scale_arcsec", type=float, default=0.4)
    # Loss-shaping
    p.add_argument("--loss_type", type=str, default="charbonnier", choices=["l1", "charbonnier"])
    p.add_argument("--charbonnier_eps", type=float, default=1e-3)
    p.add_argument("--core_l2_weight", type=float, default=0.2)
    p.add_argument("--core_info_threshold", type=float, default=0.5)
    p.add_argument("--loss_weighting", type=str, default="v10", choices=["v10", "source"],
                   help="'source': unit-free loss (no per-band rms multiplier, fixed sky floor, "
                        "core term on target S/N > core_snr_threshold relative to the source signal)")
    p.add_argument("--sky_floor", type=float, default=0.03,
                   help="minimum pixel weight on blank sky for --loss_weighting source")
    p.add_argument("--core_snr_threshold", type=float, default=5.0)
    p.add_argument("--noise_aware", action="store_true",
                   help="stems also see flux in fixed reference-noise units and the decoder "
                        "predicts that flux; the loss converts it to S/N with the target rms")
    p.add_argument("--flux_inputs", action="store_true",
                   help="stems see flux in fixed reference-noise units plus a noise-level channel "
                        "instead of a signal-to-noise map (implies --noise_aware)")
    p.add_argument("--obs_skip", action="store_true",
                   help="when the target band is in the context, blend the observed image with the "
                        "decoder prediction through a learned per-pixel gate (needs --flux_inputs)")
    p.add_argument("--ap_loss_weight", type=float, default=0.0,
                   help="weight of the aperture-scale (0.8 and 1.6 arcsec box) flux loss term")
    p.add_argument("--ap_loss_huber", type=float, default=0.0,
                   help="Huber delta (box-noise units) for the aperture-scale term; 0 = Charbonnier")
    p.add_argument("--obs_skip_smooth", type=float, nargs="*", default=[],
                   help="Gaussian sigmas (arcsec, increasing) that split the observed-minus-predicted "
                        "difference by spatial scale, each part with its own gate (needs --obs_skip)")
    p.add_argument("--p_degrade", type=float, default=0.0,
                   help="per context band, probability of adding noise during training")
    p.add_argument("--degrade_max", type=float, default=4.0,
                   help="largest factor by which added noise raises a context band's rms")
    p.add_argument("--p_visible", type=float, default=0.0,
                   help="probability that the target band also enters the context, degraded")
    p.add_argument("--input_compression", type=str, default="clamp",
                   choices=["clamp", "asinh50"],
                   help="v11: 'asinh50' replaces the hard S/N clamp with smooth compression")
    # Optimisation
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--accum_steps", type=int, default=4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    # Sampling
    p.add_argument("--n_targets_per_step", type=int, default=1)
    p.add_argument("--crop_size_rubin", type=int, default=256)
    p.add_argument("--cross_instrument_prob", type=float, default=1.0)
    p.add_argument("--p_adversarial", type=float, default=0.25)
    p.add_argument("--n_extra_max", type=int, default=2)
    # Validation / logging
    p.add_argument("--val_fraction", type=float, default=0.05)
    p.add_argument("--val_max_tiles", type=int, default=50,
                   help="validation tiles used per epoch (0 = all)")
    p.add_argument("--vis_every_n_epochs", type=int, default=2)
    p.add_argument("--wandb_project", default="JAISP-Foundation-v10")
    p.add_argument("--wandb_name", default=None)
    # Misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split_seed", type=int, default=None,
                   help="Seed of the train/val split; default: same as --seed.")
    p.add_argument("--ddp_timeout_minutes", type=int, default=120)
    p.add_argument("--checkpoint_every_n_epochs", type=int, default=2)
    p.add_argument("--persistent_workers", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    trainer_kwargs = vars(args).copy()
    resume = trainer_kwargs.pop("resume", None)
    resume_weights_only = trainer_kwargs.pop("resume_weights_only", False)
    trainer = JAISPTrainerV10(**trainer_kwargs)
    trainer.train(resume_from=resume, resume_weights_only=resume_weights_only)
