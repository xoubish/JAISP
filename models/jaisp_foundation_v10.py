"""JAISP Foundation v10 — standalone fine-scale mixed-resolution foundation.

This file is a self-contained consolidation of the v6 building blocks, the
v7 stream architecture, and the v8 fine-scale model class. It does not
import from any older v6/v7/v8/v9 module — everything required to construct,
train, and load v10 lives here.

Architecture:
  - Per-band ``BandStem`` + ``InformationMap``.
  - Two instrument streams:
      * Rubin (0.2"/px, 6 bands) — concat+project fusion (``rubin_concat=True``
        is the v9/v10 default).
      * Euclid (0.1"/px, 4 bands: VIS/Y/J/H from MER mosaics) — concat+project
        fusion.
  - ``StreamEncoder`` per stream (auto-computed depth so each stream lands at
    the chosen ``fused_pixel_scale_arcsec`` — typically 0.4"/px for v10).
  - Cross-stream fusion + transformer bottleneck.
  - Per-stream ``TargetDecoder`` upsamples the bottleneck back to the target
    band's native resolution with FiLM band conditioning.

Loss objective (v10 default = ``charbonnier`` with ``core_l2_weight``):
  - Charbonnier per-pixel loss (sqrt(diff^2 + eps^2)) — L1-like for large
    residuals, L2-like near zero so source cores stay sharp.
  - Optional extra L2 penalty on high-info pixels (``core_l2_weight``)
    that explicitly rewards getting the peak right.
  - Multiplied by tile-mean RMS so noisy bands are not ignored.

Submodule attribute names (``self.encoder``, ``self.target_decoders``, etc.)
are identical to v8 so existing v10 checkpoints
(``jaisp_v10_warmstart/checkpoint_best.pt``) load via state-dict without
modification.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ============================================================
# Band metadata
# ============================================================

RUBIN_BANDS = ["rubin_u", "rubin_g", "rubin_r", "rubin_i", "rubin_z", "rubin_y"]
EUCLID_BANDS = ["euclid_VIS", "euclid_Y", "euclid_J", "euclid_H"]
ALL_BANDS = RUBIN_BANDS + EUCLID_BANDS

NISP_BANDS = ["euclid_Y", "euclid_J", "euclid_H"]

# Stream layouts. A stream is a set of bands on one pixel grid with its own encoder.
#   "mer"         : Rubin (0.2"/px) + all four Euclid bands from the MER mosaics (0.1"/px).
#   "nisp_native" : Rubin (0.2") + VIS alone (0.1") + NISP Y/J/H at NISP's own 0.3"/px.
# stage_stride is the down-sampling factor of each encoder stage of the stream. NISP at
# 0.3" is already coarser than half the 0.4" fused grid needs, so its one stage keeps the
# sampling (stride 1) and the features are resampled 0.3" -> fused grid.
# decoder_depth overrides the number of decoder stages (default: the encoder depth).
STREAM_LAYOUTS = {
    "mer": {
        "order": ["rubin", "euclid"],
        "pixel_scales": {"rubin": 0.2, "euclid": 0.1},
        "band_slots": {"rubin": RUBIN_BANDS, "euclid": EUCLID_BANDS},
        "stage_stride": {"rubin": 2, "euclid": 2},
        "decoder_depth": {},
    },
    "nisp_native": {
        "order": ["rubin", "euclid", "nisp"],
        "pixel_scales": {"rubin": 0.2, "euclid": 0.1, "nisp": 0.3},
        "band_slots": {"rubin": RUBIN_BANDS, "euclid": ["euclid_VIS"], "nisp": NISP_BANDS},
        "stage_stride": {"rubin": 2, "euclid": 2, "nisp": 1},
        # same number of decoder stages as NISP has in the "mer" layout (euclid stream)
        "decoder_depth": {"nisp": 2},
    },
}

STREAM_LAYOUT = ["mer"]          # name of the active layout (one-element list: mutable)
STREAM_ORDER = []
STREAM_PIXEL_SCALES = {}
STREAM_BAND_SLOTS = {}
STREAM_STAGE_STRIDE = {}
STREAM_DECODER_DEPTH = {}


def set_stream_layout(name: str) -> None:
    """Select the stream layout for models built from now on.

    The module-level tables are changed in place, so modules that imported them
    see the change. Call it before constructing a model (``load_foundation``
    does, from the checkpoint config).
    """
    layout = STREAM_LAYOUTS[name]
    STREAM_LAYOUT[0] = name
    STREAM_ORDER[:] = layout["order"]
    for table, key in ((STREAM_PIXEL_SCALES, "pixel_scales"), (STREAM_BAND_SLOTS, "band_slots"),
                       (STREAM_STAGE_STRIDE, "stage_stride"), (STREAM_DECODER_DEPTH, "decoder_depth")):
        table.clear()
        table.update(layout[key])


set_stream_layout("mer")


def band_group(band_name: str) -> str:
    for stream, bands in STREAM_BAND_SLOTS.items():
        if band_name in bands:
            return stream
    raise KeyError(f"Unknown band: {band_name}")


# ============================================================
# Information map (signal-based pixel weighting)
# ============================================================

class InformationMap(nn.Module):
    """Signal-based pixel weighting: focuses loss on sources, edges, not blank sky.

    Uses an RMS-adaptive floor so that noisy bands (high RMS) retain a
    meaningful minimum weight on blank-sky pixels, penalising hallucinated
    sources that would otherwise go unpunished.
    """

    def __init__(
        self,
        snr_threshold: float = 2.0,
        min_weight: float = 0.001,
        adaptive_floor_scale: float = 0.3,
    ):
        super().__init__()
        self.snr_threshold = float(snr_threshold)
        self.min_weight = float(min_weight)
        self.adaptive_floor_scale = float(adaptive_floor_scale)
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sx)
        self.register_buffer("sobel_y", sx.transpose(-1, -2).contiguous())

    def raw(self, image: torch.Tensor, rms: torch.Tensor) -> torch.Tensor:
        """Source weight in [0, 1] before any sky floor or normalisation."""
        x = image / (rms + 1e-10)
        snr_weight = torch.sigmoid((x.abs() - self.snr_threshold) * 2.0)
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        grad = torch.sqrt(gx ** 2 + gy ** 2 + 1e-10)
        grad_max = grad.amax(dim=(2, 3), keepdim=True) + 1e-10
        grad_weight = grad / grad_max
        return torch.maximum(snr_weight, grad_weight * 0.5) ** 2

    def with_fixed_floor(self, image: torch.Tensor, rms: torch.Tensor, floor: float) -> torch.Tensor:
        """Source weights with a unit-independent sky floor, normalised to mean 1."""
        weights = self.raw(image, rms).clamp(min=float(floor))
        return weights / (weights.sum(dim=(2, 3), keepdim=True) + 1e-10) * (image.shape[2] * image.shape[3])

    def forward(self, image: torch.Tensor, rms: torch.Tensor) -> torch.Tensor:
        weights = self.raw(image, rms)
        mean_rms = rms.mean(dim=(2, 3), keepdim=True)
        adaptive_min = self.min_weight + torch.sigmoid(mean_rms - 1.0) * self.adaptive_floor_scale
        weights = weights.clamp(min=adaptive_min)
        return weights / (weights.sum(dim=(2, 3), keepdim=True) + 1e-10) * (image.shape[2] * image.shape[3])


# ============================================================
# Per-band stem
# ============================================================

def compress_snr(x, mode: str = "clamp", hi: float = 100.0):
    """Dynamic-range control for image/rms inputs and reconstruction targets.

    'clamp'   : hard clamp to [-10, 100] — v4..v10 behaviour. Erases bright-star
                cores above per-pixel S/N 100 (nb23 bright-worsener mechanism).
    'asinh50' : 50*asinh(x/50) — linear below ~50, logarithmic above (v11);
                monotone and smooth, bright cores keep sub-pixel structure.
    hi: upper clip of the 'clamp' mode (per band, see JAISPFoundationV10.set_band_clip).
    """
    if mode == "clamp":
        return x.clamp(-10.0, float(hi))
    if mode == "asinh50":
        return 50.0 * torch.asinh(x / 50.0)
    raise ValueError(f"unknown input_compression mode: {mode!r}")


def decompress_snr(y, mode: str = "clamp"):
    """Inverse of compress_snr where it exists. 'clamp' is not invertible above
    the cap — identity is returned, which is exactly what makes raw-space
    diagnostics reveal the information destroyed by clamping."""
    if mode == "clamp":
        return y
    if mode == "asinh50":
        return 50.0 * torch.sinh(y / 50.0)
    raise ValueError(f"unknown input_compression mode: {mode!r}")


class BandStem(nn.Module):
    """Per-band CNN stem.

    Noise-normalises input, clamps, then extracts local features. GroupNorm
    is used instead of BatchNorm to handle batch_size=1 cleanly.
    """

    def __init__(self, out_channels: int = 64, clamp_min: float = -10.0, clamp_max: float = 100.0,
                 compression: str = "clamp", noise_aware: bool = False, flux_inputs: bool = False):
        super().__init__()
        # flux_inputs: the stem sees NO signal-to-noise map. Its two channels are the
        # flux in fixed reference-noise units (the same number for the same sky at any
        # depth) and the log of the local noise level relative to that reference.
        self.flux_inputs = bool(flux_inputs)
        noise_aware = bool(noise_aware) or self.flux_inputs
        # noise_aware: add a second input channel, image / rms_ref, i.e. the flux
        # in units of a fixed per-band reference noise. image / rms alone is a
        # signal-to-noise map, which hides the flux scale whenever the depth
        # differs from tile to tile.
        self.noise_aware = bool(noise_aware)
        self.register_buffer("rms_ref", torch.ones(()), persistent=self.noise_aware)
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)
        self.compression = str(compression)
        self.net = nn.Sequential(
            nn.Conv2d(2 if self.noise_aware else 1, 32, 5, padding=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )

    def forward(self, image: torch.Tensor, rms: torch.Tensor) -> torch.Tensor:
        if self.flux_inputs:
            ref = self.rms_ref.to(image.dtype)
            flux = compress_snr(image / ref, self.compression, self.clamp_max)
            noise = torch.log2((rms / ref).clamp(min=1e-4)).clamp(-4.0, 8.0)
            return self.net(torch.cat([flux, noise], dim=1))
        x = image / (rms + 1e-10)
        x = compress_snr(x, self.compression, self.clamp_max)
        if self.noise_aware:
            flux = compress_snr(image / self.rms_ref.to(image.dtype), self.compression, self.clamp_max)
            x = torch.cat([x, flux], dim=1)
        return self.net(x)


# ============================================================
# Building blocks: norm, ConvNeXt, downsample, transformer, FiLM
# ============================================================

class LayerNorm2d(nn.Module):
    """LayerNorm applied over the channel dim of a [B, C, H, W] tensor."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    """ConvNeXt-style block: depthwise 7x7 conv, LayerNorm, channel-MLP."""

    def __init__(self, dim: int, expansion: int = 4):
        super().__init__()
        hidden = dim * expansion
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dw(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pw2(self.act(self.pw1(x)))
        x = x.permute(0, 3, 1, 2)
        return residual + x


class DownBlock(nn.Module):
    """Downsample 2x (LayerNorm + stride-2 conv) then N ConvNeXt blocks.

    ``stride=1`` keeps the sampling (the conv becomes a 1x1 projection).
    """

    def __init__(self, in_ch: int, out_ch: int, num_blocks: int = 2, stride: int = 2):
        super().__init__()
        self.downsample = nn.Sequential(
            LayerNorm2d(in_ch),
            nn.Conv2d(in_ch, out_ch, kernel_size=stride, stride=stride),
        )
        self.blocks = nn.Sequential(*[ConvNeXtBlock(out_ch) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.downsample(x))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block; uses MultiheadAttention (Flash Attention in PyTorch 2)."""

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: scale + shift features by a learned band embedding."""

    def __init__(self, num_bands: int, channels: int):
        super().__init__()
        self.embed = nn.Embedding(num_bands, channels * 2)
        nn.init.zeros_(self.embed.weight)

    def forward(self, x: torch.Tensor, band_idx: torch.Tensor) -> torch.Tensor:
        gb = self.embed(band_idx)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = gamma.view(x.shape[0], x.shape[1], 1, 1)
        beta = beta.view(x.shape[0], x.shape[1], 1, 1)
        return x * (1.0 + gamma) + beta


# ============================================================
# Stream fusion + encoder + decoder
# ============================================================

class StreamFuser(nn.Module):
    """Fuse per-band BandStem outputs within a stream.

    For streams with more than one band, fixed-slot concat (zero-fill missing
    bands) followed by a 1x1 projection preserves per-band information through
    the encoder. ``use_concat=False`` falls back to mean pooling.
    """

    def __init__(self, band_names: List[str], stem_ch: int, out_ch: int, use_concat: bool):
        super().__init__()
        self.band_names = list(band_names)
        self.band_to_slot = {b: i for i, b in enumerate(self.band_names)}
        self.n_slots = len(self.band_names)
        self.use_concat = use_concat and self.n_slots > 1

        if self.use_concat:
            self.proj = nn.Sequential(
                nn.Conv2d(self.n_slots * stem_ch, out_ch, kernel_size=1, bias=False),
                LayerNorm2d(out_ch),
                nn.GELU(),
            )
        self.stem_ch = stem_ch
        self.out_ch = out_ch

    def forward(self, band_feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not band_feats:
            raise ValueError("StreamFuser received no band features.")

        if not self.use_concat:
            feats = list(band_feats.values())
            return torch.stack(feats, dim=0).mean(dim=0)

        ref = next(iter(band_feats.values()))
        B, C, H, W = ref.shape
        slots = ref.new_zeros(B, self.n_slots * C, H, W)
        for band_name, feat in band_feats.items():
            idx = self.band_to_slot[band_name]
            slots[:, idx * C : (idx + 1) * C] = feat
        return self.proj(slots)


class StreamEncoder(nn.Module):
    """Per-stream ConvNeXt encoder before cross-stream fusion."""

    def __init__(
        self,
        in_ch: int,
        hidden_ch: int,
        depth: int,
        blocks_per_stage: int = 2,
        stride: int = 2,
    ):
        super().__init__()
        stages = []
        cur_ch = in_ch
        for _ in range(depth):
            stages.append(DownBlock(cur_ch, hidden_ch, blocks_per_stage, stride=stride))
            cur_ch = hidden_ch
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = [x]
        for stage in self.stages:
            x = checkpoint(stage, x, use_reentrant=False)
            feats.append(x)
        return feats


class DecoderStage(nn.Module):
    """Interpolate to a target size, fuse skip features, then refine + FiLM-condition."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, num_bands: int, blocks: int = 2):
        super().__init__()
        self.up_proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.skip_proj = nn.Conv2d(skip_ch, out_ch, kernel_size=1)
        self.blocks = nn.Sequential(*[ConvNeXtBlock(out_ch) for _ in range(blocks)])
        self.film = FiLM(num_bands, out_ch)

    def forward(
        self,
        x: torch.Tensor,
        band_idx: torch.Tensor,
        size: Tuple[int, int],
        skip: torch.Tensor = None,
    ) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        x = self.up_proj(x)
        if skip is not None:
            skip = F.interpolate(skip, size=size, mode="bilinear", align_corners=False)
            x = x + self.skip_proj(skip)
        x = self.blocks(x)
        return self.film(x, band_idx)


class TargetDecoder(nn.Module):
    """Target-resolution decoder without requiring same-stream context skips."""

    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        stage_channels: List[int],
        num_bands: int,
        blocks_per_stage: int = 2,
        with_gate: bool = False,
        n_gate_scales: int = 0,
    ):
        super().__init__()
        self.with_gate = bool(with_gate)
        self.n_gate_scales = int(n_gate_scales) if self.with_gate else 0
        stages = []
        cur_ch = in_ch
        for out_ch in stage_channels:
            stages.append(
                DecoderStage(cur_ch, skip_ch, out_ch, num_bands=num_bands, blocks=blocks_per_stage)
            )
            cur_ch = out_ch
        self.stages = nn.ModuleList(stages)
        self.out_head = nn.Sequential(
            LayerNorm2d(cur_ch),
            nn.Conv2d(cur_ch, 1, kernel_size=1),
        )
        if self.with_gate:
            # per-pixel weight (logit) given to the observed target-band image when
            # that band is part of the context (see JAISPFoundationV10.obs_skip)
            self.gate_head = nn.Sequential(
                LayerNorm2d(cur_ch),
                nn.Conv2d(cur_ch, 1, kernel_size=1),
            )
            if self.n_gate_scales > 0:
                # offsets added to the gate logit for the smoother parts of the
                # observation (see JAISPFoundationV10.obs_skip_smooth); a separate
                # head so checkpoints trained without it still load
                self.gate_lp_head = nn.Sequential(
                    LayerNorm2d(cur_ch),
                    nn.Conv2d(cur_ch, self.n_gate_scales, kernel_size=1),
                )

    def stage_sizes(self, bottleneck_hw: Tuple[int, int], target_hw: Tuple[int, int]) -> List[Tuple[int, int]]:
        cur_h, cur_w = bottleneck_hw
        h_t, w_t = target_hw
        sizes = []
        n_stages = len(self.stages)
        for i in range(n_stages):
            if i == n_stages - 1:
                next_size = (h_t, w_t)
            else:
                next_size = (
                    min(h_t, cur_h * 2),
                    min(w_t, cur_w * 2),
                )
            sizes.append(next_size)
            cur_h, cur_w = next_size
        return sizes

    def forward(
        self,
        x: torch.Tensor,
        band_idx: torch.Tensor,
        target_hw: Tuple[int, int],
        skip_maps: List[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_t, w_t = target_hw
        stage_sizes = self.stage_sizes(x.shape[-2:], (h_t, w_t))
        if skip_maps is None:
            skip_maps = [None] * len(stage_sizes)
        for stage, next_size, skip in zip(self.stages, stage_sizes, skip_maps):
            if self.training:
                x = checkpoint(stage, x, band_idx, next_size, skip, use_reentrant=False)
            else:
                x = stage(x, band_idx, next_size, skip=skip)
        if self.with_gate:
            gate = self.gate_head(x)
            if self.n_gate_scales > 0:
                gate = torch.cat([gate, gate + self.gate_lp_head(x)], dim=1)
            return self.out_head(x), gate
        return self.out_head(x)


# ============================================================
# Auto depth / decoder channel computation
# ============================================================

def compute_stream_depths(fused_pixel_scale: float) -> Dict[str, int]:
    """Compute stream encoder depths to reach the target fused scale.

    Each stride-2 ConvNeXt DownBlock doubles the effective pixel scale.
    ``depth = round(log2(fused_pixel_scale / instrument_pixel_scale))``.

    Examples::
        0.8"/px → Rubin depth=2 (0.2→0.4→0.8), Euclid depth=3 (0.1→0.2→0.4→0.8)
        0.4"/px → Rubin depth=1 (0.2→0.4),     Euclid depth=2 (0.1→0.2→0.4)
        0.2"/px → Rubin depth=0 (stays at 0.2), Euclid depth=1 (0.1→0.2)
    """
    depths = {}
    for stream, base_scale in STREAM_PIXEL_SCALES.items():
        d = max(1, round(math.log2(fused_pixel_scale / base_scale)))
        depths[stream] = d
    return depths


def decoder_stage_channels(stream_depth: int, hidden_ch: int) -> List[int]:
    """Derive TargetDecoder stage channels from encoder depth.

    Examples (hidden_ch=256):
        depth=1 → [128]
        depth=2 → [256, 128]
        depth=3 → [256, 128, 64]
    """
    if stream_depth <= 1:
        return [hidden_ch // 2]
    if stream_depth == 2:
        return [hidden_ch, hidden_ch // 2]
    channels = [hidden_ch]
    ch = hidden_ch
    for _ in range(stream_depth - 1):
        ch = max(ch // 2, 64)
        channels.append(ch)
    return channels


# ============================================================
# V10 Encoder
# ============================================================

class JAISPMixedEncoderV10(nn.Module):
    """Mixed-resolution encoder with configurable stream depths.

    Submodule attribute names match V8 so existing v10 checkpoints load via
    state-dict without remapping.
    """

    def __init__(
        self,
        band_names: List[str],
        stem_ch: int = 64,
        hidden_ch: int = 256,
        blocks_per_stage: int = 2,
        transformer_depth: int = 4,
        transformer_heads: int = 8,
        fused_pixel_scale_arcsec: float = 0.4,
        stream_branch_depths: Optional[Dict[str, int]] = None,
        rubin_concat: bool = True,
        input_compression: str = "clamp",
        noise_aware: bool = False,
        flux_inputs: bool = False,
    ):
        super().__init__()
        self.band_names = list(band_names)
        self.input_compression = str(input_compression)
        self.flux_inputs = bool(flux_inputs)
        self.noise_aware = bool(noise_aware) or self.flux_inputs
        self.stem_ch = stem_ch
        self.hidden_ch = hidden_ch
        self.fused_pixel_scale_arcsec = float(fused_pixel_scale_arcsec)
        self.rubin_concat = bool(rubin_concat)

        if stream_branch_depths is None:
            stream_branch_depths = compute_stream_depths(fused_pixel_scale_arcsec)
        self.stream_branch_depths = dict(stream_branch_depths)

        self.stems = nn.ModuleDict(
            {b: BandStem(stem_ch, compression=input_compression, noise_aware=self.noise_aware,
                         flux_inputs=self.flux_inputs)
             for b in band_names})
        self.info_maps = nn.ModuleDict({b: InformationMap() for b in band_names})

        self.stream_fusers = nn.ModuleDict({
            stream: StreamFuser(STREAM_BAND_SLOTS[stream], stem_ch, stem_ch,
                                use_concat=self.rubin_concat if stream == "rubin" else True)
            for stream in STREAM_ORDER
        })

        self.stream_encoders = nn.ModuleDict({
            stream: StreamEncoder(
                in_ch=stem_ch,
                hidden_ch=hidden_ch,
                depth=self.stream_branch_depths[stream],
                blocks_per_stage=blocks_per_stage,
                stride=STREAM_STAGE_STRIDE[stream],
            )
            for stream in STREAM_ORDER
        })
        self.skip_projs = nn.ModuleDict({
            stream: nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(stem_ch if level == 0 else hidden_ch, hidden_ch, kernel_size=1),
                    LayerNorm2d(hidden_ch),
                    nn.GELU(),
                )
                for level in range(self.stream_branch_depths[stream] + 1)
            ])
            for stream in STREAM_ORDER
        })
        self.stream_embeddings = nn.Embedding(len(STREAM_ORDER), hidden_ch)

        self.transformer = nn.ModuleList(
            [TransformerBlock(hidden_ch, transformer_heads) for _ in range(transformer_depth)]
        )
        self.transformer_norm = nn.LayerNorm(hidden_ch)

    @staticmethod
    def _make_2d_sincos(H: int, W: int, dim: int, device: torch.device) -> torch.Tensor:
        assert dim % 4 == 0
        d = dim // 2
        freq = torch.pow(10000.0, -torch.arange(0, d, 2, device=device, dtype=torch.float32) / d)
        y_pos = torch.arange(H, device=device, dtype=torch.float32)
        x_pos = torch.arange(W, device=device, dtype=torch.float32)
        pe_y = torch.cat([torch.outer(y_pos, freq).sin(), torch.outer(y_pos, freq).cos()], dim=-1)
        pe_x = torch.cat([torch.outer(x_pos, freq).sin(), torch.outer(x_pos, freq).cos()], dim=-1)
        pe = torch.cat([
            pe_y.unsqueeze(1).expand(-1, W, -1),
            pe_x.unsqueeze(0).expand(H, -1, -1),
        ], dim=-1)
        return pe.reshape(1, H * W, dim)

    def _estimate_fused_hw(self, context_images: Dict[str, torch.Tensor]) -> Tuple[int, int]:
        heights, widths = [], []
        for band, img in context_images.items():
            scale = STREAM_PIXEL_SCALES[band_group(band)]
            heights.append(int(round(img.shape[-2] * scale / self.fused_pixel_scale_arcsec)))
            widths.append(int(round(img.shape[-1] * scale / self.fused_pixel_scale_arcsec)))
        h = max(1, int(round(sum(heights) / max(1, len(heights)))))
        w = max(1, int(round(sum(widths) / max(1, len(widths)))))
        return h, w

    @staticmethod
    def _stream_feature_scales(stream: str, n_levels: int) -> List[float]:
        base = STREAM_PIXEL_SCALES[stream]
        return [base * (STREAM_STAGE_STRIDE[stream] ** level) for level in range(n_levels)]

    @staticmethod
    def _closest_scale_index(scales: List[float], desired_scale: float) -> int:
        desired_scale = max(float(desired_scale), 1e-6)
        # equal scales (a stride-1 stage): take the deepest level
        return min(
            range(len(scales)),
            key=lambda idx: (abs(math.log2(max(scales[idx], 1e-6) / desired_scale)), -idx),
        )

    def build_target_skips(
        self,
        stream_pyramids: Dict[str, List[torch.Tensor]],
        target_band: str,
        target_hw: Tuple[int, int],
        stage_sizes: List[Tuple[int, int]],
    ) -> List[torch.Tensor]:
        target_stream = band_group(target_band)
        target_scale = STREAM_PIXEL_SCALES[target_stream]
        target_h, target_w = target_hw
        skip_maps = []
        for size in stage_sizes:
            stage_h, stage_w = size
            desired_scale = 0.5 * (
                target_scale * (target_h / max(stage_h, 1))
                + target_scale * (target_w / max(stage_w, 1))
            )
            fused = []
            for stream_idx, stream in enumerate(STREAM_ORDER):
                pyramids = stream_pyramids.get(stream)
                if not pyramids:
                    continue
                scales = self._stream_feature_scales(stream, len(pyramids))
                level_idx = self._closest_scale_index(scales, desired_scale)
                feat = self.skip_projs[stream][level_idx](pyramids[level_idx])
                feat = F.interpolate(feat, size=size, mode="bilinear", align_corners=False)
                feat = feat + self.stream_embeddings.weight[stream_idx].view(1, -1, 1, 1)
                fused.append(feat)
            skip = torch.stack(fused, dim=0).mean(dim=0) if fused else None
            skip_maps.append(skip)
        return skip_maps

    def forward(
        self,
        context_images: Dict[str, torch.Tensor],
        context_rms: Dict[str, torch.Tensor],
    ) -> Dict:
        stem_feats = {stream: {} for stream in STREAM_ORDER}
        for band, img in context_images.items():
            rms = context_rms[band]
            stream = band_group(band)
            stem_feats[stream][band] = self.stems[band](img, rms)

        fused_hw = self._estimate_fused_hw(context_images)
        stream_maps = {}
        stream_pyramids = {}
        stream_encoded = []

        for stream_idx, stream in enumerate(STREAM_ORDER):
            band_feats = stem_feats[stream]
            if not band_feats:
                continue
            x = self.stream_fusers[stream](band_feats)
            pyramids = self.stream_encoders[stream](x)
            stream_pyramids[stream] = pyramids
            latent = pyramids[-1]
            latent = F.interpolate(latent, size=fused_hw, mode="bilinear", align_corners=False)
            latent = latent + self.stream_embeddings.weight[stream_idx].view(1, -1, 1, 1)
            stream_maps[stream] = latent
            stream_encoded.append(latent)

        if not stream_encoded:
            raise ValueError("No context streams available.")

        x = torch.stack(stream_encoded, dim=0).mean(dim=0)
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        pe = self._make_2d_sincos(H, W, C, x.device)
        tokens = tokens + pe
        for blk in self.transformer:
            tokens = blk(tokens)
        tokens = self.transformer_norm(tokens)
        bottleneck = tokens.transpose(1, 2).view(B, C, H, W)

        return {
            "bottleneck": bottleneck,
            "stream_maps": stream_maps,
            "stream_pyramids": stream_pyramids,
            "fused_hw": fused_hw,
        }


# ============================================================
# V10 Foundation Model
# ============================================================

class JAISPFoundationV10(nn.Module):
    """Fine-scale mixed-resolution foundation with v10 loss-shaping.

    Default loss is Charbonnier with a small core-L2 term — these are the
    settings used to train ``jaisp_v10_warmstart``. Pass ``loss_type='l1'``
    and ``core_l2_weight=0`` to recover v8/v9 behaviour.

    Submodule attribute names (``self.encoder``, ``self.target_decoders``)
    match v8 so existing v10 checkpoints load via state-dict.
    """

    def __init__(
        self,
        band_names: List[str] = ALL_BANDS,
        stem_ch: int = 64,
        hidden_ch: int = 256,
        blocks_per_stage: int = 2,
        transformer_depth: int = 4,
        transformer_heads: int = 8,
        fused_pixel_scale_arcsec: float = 0.4,
        rubin_concat: bool = True,
        loss_type: str = "charbonnier",
        charbonnier_eps: float = 1e-3,
        core_l2_weight: float = 0.5,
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
        obs_skip_smooth: Tuple[float, ...] = (),
    ):
        super().__init__()
        # obs_skip_smooth: Gaussian sigmas in arcsec, increasing (e.g. 0.15 0.4).
        # With a single per-pixel gate, taking the flux of a faint source from the
        # observed image also takes its pixel noise (speckle on the source). Here the
        # difference (observed - predicted) is split by spatial scale,
        #   fine = r - G1 r,  middle = G1 r - G2 r,  coarse = G2 r,
        # and each part has its own gate, so the smooth parts (flux, little noise)
        # can be taken from the observation while the fine part (mostly noise unless
        # the pixel is bright) is left out. Equal gates reproduce the single gate.
        self.obs_skip_smooth = tuple(float(v) for v in (obs_skip_smooth or ()))
        # ap_loss_weight: weight of an aperture-scale loss term, the error of the
        # prediction summed over ~0.8" and ~1.6" boxes in units of the box noise.
        # A per-pixel loss alone lets small errors that are coherent across a source
        # add up in the integrated flux; this term penalises them directly.
        self.ap_loss_weight = float(ap_loss_weight)
        # ap_loss_huber > 0: the box term is a Huber loss with this delta (in box-noise
        # units), i.e. quadratic for small errors. A quadratic loss fits the mean of the
        # noisy target; an absolute-value loss fits its median, which biases faint
        # sources low. 0 keeps the Charbonnier (absolute-value) form.
        self.ap_loss_huber = float(ap_loss_huber)
        # obs_skip: when the target band is itself in the context (a shallower or
        # noisier observation of it), the output is a per-pixel blend
        #   g * observed + (1 - g) * decoder prediction,   g = sigmoid(gate) in [0, 1],
        # so a well-measured pixel can be passed through exactly instead of being
        # re-synthesised by the network. Needs flux_inputs (output in flux units).
        self.obs_skip = bool(obs_skip)
        if self.obs_skip and not flux_inputs:
            raise ValueError("obs_skip requires flux_inputs")
        # flux_inputs: stems see flux in reference-noise units plus a noise-level
        # channel, and no S/N map (see BandStem); implies noise_aware.
        self.flux_inputs = bool(flux_inputs)
        noise_aware = bool(noise_aware) or self.flux_inputs
        # noise_aware: stems also see the flux in fixed reference-noise units, and
        # the decoder predicts S/N at the reference depth (depth-independent); the
        # loss rescales it by rms_ref / (median rms of the target). See BandStem.
        self.noise_aware = bool(noise_aware)
        self.band_names = list(band_names)
        self.band_to_idx = {b: i for i, b in enumerate(self.band_names)}
        self.rubin_concat = bool(rubin_concat)
        self.input_compression = str(input_compression)
        # 'v10'   : per-band loss multiplied by the band's mean rms (native units),
        #           rms-dependent sky floor, core = normalised info weight > threshold.
        # 'source': unit-free. No rms multiplier, fixed sky floor, core = target
        #           S/N > core_snr_threshold, and the core term is the unexplained
        #           fraction of the source signal (so one bright star cannot swamp it).
        # Optional fixed per-band loss multipliers, replacing the band's mean rms in
        # the 'v10' weighting (which depends on the units the tiles are stored in).
        self.band_loss_weight: Dict[str, float] = {}
        # upper clip (in sky-noise units per pixel) of inputs and targets, per band;
        # bands not listed use 100. Set with set_band_clip.
        self.band_clip: Dict[str, float] = {}
        self.stream_layout = STREAM_LAYOUT[0]
        self.loss_weighting = str(loss_weighting).lower()
        if self.loss_weighting not in ("v10", "source"):
            raise ValueError(f"loss_weighting must be 'v10' or 'source', got {loss_weighting!r}")
        self.sky_floor = float(sky_floor)
        self.core_snr_threshold = float(core_snr_threshold)

        self.loss_type = str(loss_type).lower()
        if self.loss_type not in ("l1", "charbonnier"):
            raise ValueError(f"loss_type must be 'l1' or 'charbonnier', got {loss_type!r}")
        self.charbonnier_eps = float(charbonnier_eps)
        self.core_l2_weight = float(core_l2_weight)
        self.core_info_threshold = float(core_info_threshold)

        stream_depths = compute_stream_depths(fused_pixel_scale_arcsec)

        self.encoder = JAISPMixedEncoderV10(
            band_names=self.band_names,
            stem_ch=stem_ch,
            hidden_ch=hidden_ch,
            blocks_per_stage=blocks_per_stage,
            transformer_depth=transformer_depth,
            transformer_heads=transformer_heads,
            fused_pixel_scale_arcsec=fused_pixel_scale_arcsec,
            stream_branch_depths=stream_depths,
            rubin_concat=self.rubin_concat,
            input_compression=self.input_compression,
            noise_aware=self.noise_aware,
            flux_inputs=self.flux_inputs,
        )

        num_bands = len(self.band_names)
        decoder_depths = {s: STREAM_DECODER_DEPTH.get(s, stream_depths[s]) for s in STREAM_ORDER}
        self.target_decoders = nn.ModuleDict({
            stream: TargetDecoder(
                hidden_ch, hidden_ch,
                decoder_stage_channels(decoder_depths[stream], hidden_ch),
                num_bands, blocks_per_stage, with_gate=self.obs_skip, n_gate_scales=len(self.obs_skip_smooth),
            )
            for stream in STREAM_ORDER
        })

        self._init_weights()
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"JAISPFoundationV10: {n_params/1e6:.1f}M trainable parameters")
        print(f"  stem_ch={stem_ch}, hidden_ch={hidden_ch}, "
              f"fused_scale={fused_pixel_scale_arcsec:.2f}\"/px")
        print(f"  stream_layout={self.stream_layout}  stream_depths={stream_depths}  "
              f"stage_stride={dict(STREAM_STAGE_STRIDE)}")
        print(f"  rubin_concat={self.rubin_concat}  "
              f"({'symmetric concat fusion' if self.rubin_concat else 'mean fusion'})")
        print(f"  loss_type={self.loss_type}  charbonnier_eps={self.charbonnier_eps:g}  "
              f"core_l2_weight={self.core_l2_weight:g}  core_info_thr={self.core_info_threshold:g}")
        print(f"  noise_aware={self.noise_aware}  flux_inputs={self.flux_inputs}  obs_skip={self.obs_skip}  obs_skip_smooth={self.obs_skip_smooth}")
        print(f"  loss_weighting={self.loss_weighting}  sky_floor={self.sky_floor:g}  "
              f"core_snr_thr={self.core_snr_threshold:g}")
        for stream in STREAM_ORDER:
            chs = decoder_stage_channels(decoder_depths[stream], hidden_ch)
            print(f"  {stream} decoder channels: {chs}")

    def set_rms_ref(self, rms_ref: Dict[str, float]) -> None:
        """Set the per-band reference noise (same units as the images)."""
        for band, value in rms_ref.items():
            self.encoder.stems[band].rms_ref.fill_(float(value))

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if self.obs_skip:
            # start every gate at 0.5 (zero logit) rather than a saturated random value
            for dec in self.target_decoders.values():
                nn.init.zeros_(dec.gate_head[1].weight)
                nn.init.zeros_(dec.gate_head[1].bias)
                if dec.n_gate_scales > 0:
                    nn.init.zeros_(dec.gate_lp_head[1].weight)
                    nn.init.zeros_(dec.gate_lp_head[1].bias)

    def encode(
        self,
        context_images: Dict[str, torch.Tensor],
        context_rms: Dict[str, torch.Tensor],
    ) -> Dict:
        return self.encoder(context_images, context_rms)

    def _clip(self, band: str) -> float:
        return float(self.band_clip.get(band, 100.0))

    def set_band_clip(self, band_clip) -> None:
        """Per-band upper clip of the clamp compression (default 100 sky sigma per pixel).
        Native 0.3" NISP pixels collect ~2.7x the per-pixel S/N of the MER 0.1" pixels
        for the same source, so the same clip removes sources 2.7x fainter there."""
        self.band_clip = {k: float(v) for k, v in dict(band_clip or {}).items()}
        for b, stem in self.encoder.stems.items():
            stem.clamp_max = float(self.band_clip.get(b, 100.0))

    def forward(
        self,
        context_images: Dict[str, torch.Tensor],
        context_rms: Dict[str, torch.Tensor],
        target_band: str,
        target_image: torch.Tensor,
        target_rms: torch.Tensor,
    ) -> Dict:
        enc_out = self.encoder(context_images, context_rms)

        B = target_image.shape[0]
        band_idx = torch.full(
            (B,), self.band_to_idx[target_band],
            dtype=torch.long, device=target_image.device,
        )
        target_stream = band_group(target_band)
        decoder = self.target_decoders[target_stream]
        stage_sizes = decoder.stage_sizes(
            enc_out["bottleneck"].shape[-2:], target_image.shape[-2:],
        )
        skip_maps = self.encoder.build_target_skips(
            enc_out["stream_pyramids"], target_band,
            target_image.shape[-2:], stage_sizes,
        )
        pred = decoder(
            enc_out["bottleneck"], band_idx,
            target_image.shape[-2:], skip_maps=skip_maps,
        )

        gate = None
        if self.obs_skip:
            pred, gate_logit = pred
            if target_band in context_images:
                ref = self.encoder.stems[target_band].rms_ref
                obs = context_images[target_band].float() / ref.float()
                gates = torch.sigmoid(gate_logit.float())
                gate = gates[:, :1]
                pred = pred.float()
                if self.obs_skip_smooth:
                    pix = STREAM_PIXEL_SCALES[target_stream]
                    resid = obs - pred
                    out = pred
                    for i, sigma in enumerate(self.obs_skip_smooth):
                        smooth = _gaussian_blur(resid, sigma / pix)
                        out = out + gates[:, i:i + 1] * (resid - smooth)
                        resid = smooth
                    pred = out + gates[:, -1:] * resid
                else:
                    pred = gate * obs + (1.0 - gate) * pred
                # Above the clip limit of the training target the network has no
                # supervision; use the observation itself there.
                pred = torch.where(obs > self._clip(target_band), obs, pred)

        pred_flux = pred
        if self.noise_aware:
            # Decoder output is the S/N the pixel would have at the reference depth;
            # rescale it to this image's depth with ONE sky noise level per image
            # (the median of the rms map). The per-pixel rms cannot be used here:
            # it includes source Poisson noise and rises several-fold on bright
            # sources, which would force the decoder to output a huge range.
            ref = self.encoder.stems[target_band].rms_ref
            sky_rms = target_rms.float().flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
            pred = pred_flux * (ref / (sky_rms + 1e-10)).to(pred_flux.dtype)
            if self.input_compression != "clamp":
                # smooth compression is applied to the prediction as well, so the
                # decoder output stays linear in flux at any brightness (a hard clamp
                # on the prediction would have no gradient, so it is left off there)
                pred = compress_snr(pred, self.input_compression)

        if self.flux_inputs:
            # Flux formulation: the target is the image over the SAME single sky noise
            # level, so the decoder output (pred_flux_ref) is exactly flux / rms_ref
            # at any brightness, with no per-pixel (source Poisson) noise folded in.
            target_norm = compress_snr(target_image / (sky_rms + 1e-10).to(target_image.dtype),
                                       self.input_compression, self._clip(target_band))
        else:
            target_norm = compress_snr(target_image / (target_rms + 1e-10), self.input_compression, self._clip(target_band))
        source_mode = self.loss_weighting == "source"
        info_map = self.encoder.info_maps[target_band]
        if source_mode:
            info_w = info_map.with_fixed_floor(target_image, target_rms, self.sky_floor)
        else:
            info_w = info_map(target_image, target_rms)
        pred_loss = pred
        if self.obs_skip and self.input_compression == "clamp":
            # The target is clipped to [-10, 100] but the passed-through observed
            # flux is not: where the target sits on a clip limit, any prediction
            # beyond that limit is consistent with it and must not be penalised
            # (otherwise bright stars would push the gate away from the observation).
            clip = self._clip(target_band)
            pred_loss = torch.where(target_norm >= clip, pred.clamp(max=clip), pred)
            pred_loss = torch.where(target_norm <= -10.0, pred_loss.clamp(min=-10.0), pred_loss)
        pixel_diff = pred_loss - target_norm

        if self.loss_type == "charbonnier":
            per_pixel = torch.sqrt(pixel_diff * pixel_diff + self.charbonnier_eps ** 2)
        else:
            per_pixel = pixel_diff.abs()
        pixel_loss = (info_w * per_pixel).mean()

        if self.core_l2_weight > 0 and source_mode:
            core = (target_norm > self.core_snr_threshold).float()
            signal = (core * target_norm * target_norm).sum().clamp(min=1.0)
            core_loss = (core * pixel_diff * pixel_diff).sum() / signal
        elif self.core_l2_weight > 0:
            high_info = (info_w > self.core_info_threshold).float()
            n_high = high_info.sum().clamp(min=1.0)
            core_loss = (high_info * pixel_diff * pixel_diff).sum() / n_high
        else:
            core_loss = pixel_diff.new_zeros(())

        ap_loss = pixel_diff.new_zeros(())
        if self.ap_loss_weight > 0:
            pix = STREAM_PIXEL_SCALES[target_stream]
            d = pixel_diff.float()
            for box_arcsec in (0.8, 1.6):
                k = max(2, int(round(box_arcsec / pix)))
                if min(d.shape[-2:]) < k:
                    continue
                # box mean times k = box sum / sqrt(N): error in units of the box noise
                dk = F.avg_pool2d(d, k, stride=max(1, k // 2)) * k
                if self.ap_loss_huber > 0:
                    ap_loss = ap_loss + 0.5 * F.huber_loss(dk, torch.zeros_like(dk), delta=self.ap_loss_huber)
                else:
                    ap_loss = ap_loss + 0.5 * torch.sqrt(dk * dk + self.charbonnier_eps ** 2).mean()

        if source_mode:
            rms_weight = target_rms.new_ones(())
        elif target_band in self.band_loss_weight:
            rms_weight = target_rms.new_tensor(self.band_loss_weight[target_band])
        else:
            rms_weight = target_rms.mean().clamp(min=0.1)
        loss = rms_weight * (pixel_loss + self.core_l2_weight * core_loss + self.ap_loss_weight * ap_loss)

        return {
            "loss": loss,
            "pred": pred.detach(),
            "pred_flux_ref": pred_flux.detach(),
            "gate": None if gate is None else gate.detach(),
            "target_norm": target_norm.detach(),
            "info_weights": info_w.detach(),
            "rms_weight": rms_weight.detach(),
            "pixel_loss_norm": pixel_loss.detach(),
            "core_loss_norm": core_loss.detach(),
            "ap_loss_norm": ap_loss.detach(),
            "fused_hw": enc_out["fused_hw"],
        }


def _gaussian_blur(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable Gaussian blur of a (B, C, H, W) map, reflect-padded, unit sum."""
    radius = max(1, int(math.ceil(3.0 * sigma_px)))
    radius = min(radius, min(x.shape[-2:]) - 1)
    g = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (g / sigma_px) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


# ============================================================
# Optimizer & scheduler factories
# ============================================================

def create_optimizer(model: nn.Module, lr: float = 3e-4, weight_decay: float = 0.05) -> torch.optim.Optimizer:
    """AdamW with separate weight decay groups (no decay on biases / norms / embeddings)."""
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or "bias" in name or "norm" in name or "embed" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr=lr,
    )


def create_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    """Linear warmup → cosine decay."""
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=1e-6)
    return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])


__all__ = [
    # Constants
    "ALL_BANDS",
    "RUBIN_BANDS",
    "EUCLID_BANDS",
    "STREAM_ORDER",
    "STREAM_PIXEL_SCALES",
    "STREAM_BAND_SLOTS",
    # Helpers
    "band_group",
    "compute_stream_depths",
    "decoder_stage_channels",
    "create_optimizer",
    "create_scheduler",
    # Building blocks
    "InformationMap",
    "BandStem",
    "LayerNorm2d",
    "ConvNeXtBlock",
    "DownBlock",
    "TransformerBlock",
    "FiLM",
    "StreamFuser",
    "StreamEncoder",
    "DecoderStage",
    "TargetDecoder",
    # Model
    "JAISPMixedEncoderV10",
    "JAISPFoundationV10",
]
