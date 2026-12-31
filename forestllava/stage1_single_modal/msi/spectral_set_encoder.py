"""Spectral-main MSI encoder with a DeCUR contextual branch.

Input shape: [B, 1, 12, 6, 6].

The spectral branch uses pixel-level encoding and Perceiver pooling. A gated residual combines contextual features from the DeCUR backbone."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

from forestllava.common.model.encoder_geo_mlp import EncoderGeoMLP
from forestllava.common.model.hierarchy_heads import HierarchyHeads
from forestllava.common.model.center_prior import CenterAwareTokenDropout
from forestllava.stage1_single_modal.msi.shared_blocks import PerceiverPooling, SpectralIndices
from forestllava.stage1_single_modal.msi.spectral_blocks import (
    BandDropout,
    BrightnessContrastJitter,
    GeometricAugment,
    PixelSpectralEncoder,
    SpectralNoise,
)
from forestllava.stage1_single_modal.msi.assets import DEFAULT_DECUR_MSI_CKPT


def _pad_msi_12_to_13(x: torch.Tensor) -> torch.Tensor:
    """Pad a 12-band MSI tensor to 13 channels for the DeCUR input convention."""
    if x.size(1) != 12:
        raise ValueError(f"Expected MSI channels=12, got {tuple(x.shape)}")
    zeros = torch.zeros(x.size(0), 1, x.size(2), x.size(3), device=x.device, dtype=x.dtype)
    return torch.cat([x[:, :10], zeros, x[:, 10:12]], dim=1)


class LoRAConv2d(nn.Module):
    """Conv2d LoRA: frozen Conv2d(x) + scale * B(A(x))。"""

    def __init__(self, conv: nn.Conv2d, r: int = 4, alpha: float = 8.0, dropout: float = 0.05):
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be positive.")
        self.conv = conv
        self.scaling = alpha / r
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        for p in self.conv.parameters():
            p.requires_grad_(False)

        self.lora_A = nn.Conv2d(conv.in_channels, r, kernel_size=1, stride=1, padding=0, bias=False)
        self.lora_B = nn.Conv2d(
            r,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=False,
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling


def _replace_module(root: nn.Module, full_name: str, new_module: nn.Module) -> None:
    parent = root
    parts = full_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


class DeCURMSILoRAGlobalBranch(nn.Module):
    """DeCUR RN50-MS global branch, default layer3+layer4 Conv-LoRA adaptation."""

    def __init__(
        self,
        checkpoint_path: str = DEFAULT_DECUR_MSI_CKPT,
        out_dim: int = 512,
        dropout: float = 0.05,
        resize_to: int = 224,
        lora_r: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.05,
        lora_scope: str = "layer3_layer4",
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.resize_to = resize_to
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_scope = lora_scope
        self.injected_lora_modules: List[str] = []

        backbone = resnet50(weights=None)
        backbone.conv1 = nn.Conv2d(13, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if load_pretrained:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(state_dict, dict) and "model" in state_dict:
                state_dict = state_dict["model"]
            msg = backbone.load_state_dict(state_dict, strict=False)
            self.load_report = {
                "missing_keys": list(msg.missing_keys),
                "unexpected_keys": list(msg.unexpected_keys),
                "checkpoint_path": checkpoint_path,
            }
        else:
            self.load_report = {
                "missing_keys": [],
                "unexpected_keys": [],
                "checkpoint_path": checkpoint_path,
                "loaded": 0,
                "reason": "pretrained_loading_disabled",
            }

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.proj = nn.Sequential(
            nn.LayerNorm(2048),
            nn.Linear(2048, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, out_dim),
        )
        self._init_proj()

    def _init_proj(self) -> None:
        for m in self.proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def inject_layer4_lora(self) -> List[str]:
        if self.injected_lora_modules:
            return self.injected_lora_modules
        targets = []
        if self.lora_scope == "layer4":
            prefixes = ("layer4.",)
        elif self.lora_scope in {"layer3_layer4", "layer34"}:
            prefixes = ("layer3.", "layer4.")
        elif self.lora_scope == "all":
            prefixes = ("layer1.", "layer2.", "layer3.", "layer4.")
        else:
            raise ValueError(f"Unsupported DeCUR LoRA scope: {self.lora_scope}")
        for name, module in self.named_modules():
            if not isinstance(module, nn.Conv2d):
                continue
            if not name.startswith(prefixes):
                continue
            if name.endswith(("conv1", "conv2", "conv3", "downsample.0")):
                targets.append((name, module))
        for name, module in targets:
            _replace_module(self, name, LoRAConv2d(module, self.lora_r, self.lora_alpha, self.lora_dropout))
            self.injected_lora_modules.append(name)
        return self.injected_lora_modules

    def configure_trainable(self, mode: str = "lora") -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.proj.parameters():
            p.requires_grad_(True)

        if mode == "frozen":
            return
        if mode == "lora":
            self.inject_layer4_lora()
            for name, p in self.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    p.requires_grad_(True)
            return
        if mode == "layer4":
            for p in self.layer4.parameters():
                p.requires_grad_(True)
            return
        if mode == "layer3":
            for module in (self.layer3, self.layer4):
                for p in module.parameters():
                    p.requires_grad_(True)
            return
        if mode == "full":
            for p in self.parameters():
                p.requires_grad_(True)
            return
        raise ValueError(f"Unsupported DeCUR train mode: {mode}")

    def forward(self, x12: torch.Tensor) -> torch.Tensor:
        x = _pad_msi_12_to_13(x12)
        if x.shape[-2:] != (self.resize_to, self.resize_to):
            x = F.interpolate(x, size=(self.resize_to, self.resize_to), mode="bilinear", align_corners=False)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.proj(torch.flatten(x, 1))


class SpectralMainDeCURFusion(nn.Module):
    """Combine spectral features with a gated, orthogonal DeCUR residual."""

    def __init__(self, feature_dim: int = 512, dropout: float = 0.05, decur_init: float = 0.20, decur_max: float = 0.35):
        super().__init__()
        self.decur_max = float(decur_max)
        self.decur_prior = nn.Parameter(torch.tensor(float(decur_init)))
        self.decur_residual = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, feature_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim // 2, 1),
        )
        self.final_norm = nn.LayerNorm(feature_dim)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, spectral: torch.Tensor, decur: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.gate(torch.cat([spectral, decur], dim=-1)))
        prior = self.decur_prior.clamp(0.0, self.decur_max)
        agreement = F.cosine_similarity(spectral, decur, dim=-1, eps=1e-6).unsqueeze(-1)
        agreement_gate = torch.sigmoid(4.0 * (agreement - 0.05))
        scale = gate * agreement_gate * prior
        anchor = F.normalize(spectral, dim=-1)
        decur_residual = self.decur_residual(decur)
        decur_residual = decur_residual - (decur_residual * anchor).sum(dim=-1, keepdim=True) * anchor
        fused = spectral + scale * decur_residual
        return self.final_norm(fused), scale


class CenterAwareSpectralPooling(nn.Module):
    """Pool spectral tokens with greater weight on the patch center, where the point label is assigned."""

    def __init__(self, token_dim: int = 256, out_dim: int = 512, grid_size: int = 6, strength_init: float = 0.35):
        super().__init__()
        self.grid_size = grid_size
        self.content_score = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 1))
        self.proj = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, out_dim))
        self.center_strength = nn.Parameter(torch.tensor(float(strength_init)))
        yy, xx = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij")
        center = (grid_size - 1) / 2.0
        dist = torch.sqrt((yy.float() - center) ** 2 + (xx.float() - center) ** 2)
        bias = -dist / dist.max().clamp_min(1.0)
        self.register_buffer("center_bias", bias.reshape(1, grid_size * grid_size, 1), persistent=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if tokens.size(1) != self.grid_size * self.grid_size:
            pooled = tokens.mean(dim=1)
            weights = torch.full(
                (tokens.size(0), tokens.size(1), 1),
                1.0 / max(tokens.size(1), 1),
                device=tokens.device,
                dtype=tokens.dtype,
            )
            return self.proj(pooled), weights
        logits = self.content_score(tokens) + self.center_strength.clamp(0.0, 1.5) * self.center_bias.to(tokens.dtype)
        weights = torch.softmax(logits, dim=1)
        pooled = (tokens * weights).sum(dim=1)
        return self.proj(pooled), weights


class CenterWeightedPatchPrior(nn.Module):
    """Apply a lightweight center-reliability prior while preserving the mean scale of the patch."""

    def __init__(self, grid_size: int = 6, strength_init: float = 0.12):
        super().__init__()
        self.grid_size = grid_size
        self.strength = nn.Parameter(torch.tensor(float(strength_init)))
        yy, xx = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij")
        center = (grid_size - 1) / 2.0
        dist = torch.sqrt((yy.float() - center) ** 2 + (xx.float() - center) ** 2)
        bias = 1.0 - dist / dist.max().clamp_min(1.0)
        bias = bias - bias.mean()
        self.register_buffer("center_bias", bias.view(1, 1, grid_size, grid_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.grid_size, self.grid_size):
            return x
        weight = 1.0 + self.strength.clamp(0.0, 0.35) * self.center_bias.to(dtype=x.dtype, device=x.device)
        weight = weight / weight.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return x * weight


class SpectralTraitTokenMixer(nn.Module):
    """Build compact MSI trait tokens from normalized bands and spectral indices."""

    def __init__(self, embed_dim: int = 256, dropout: float = 0.05):
        super().__init__()
        # Channel layout after SpectralIndices: 12 raw bands + 8 indices.
        self.groups = (
            (0, 1, 2),          # visible
            (3, 4, 5, 7),       # red-edge
            (6, 7, 12, 19),     # NIR + NDVI/NDRE
            (8, 9, 14, 18),     # SWIR + NBR/SWIR-NIR
        )
        self.group_mlps = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(len(group)),
                nn.Linear(len(group), embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, embed_dim),
            )
            for group in self.groups
        ])
        self.trait_type = nn.Parameter(torch.randn(1, len(self.groups), embed_dim) * 0.02)

    def forward(self, spectra: torch.Tensor) -> torch.Tensor:
        """
        Args:
            spectra: [B, N, C], normalized MSI bands with optional spectral indices.
        Returns:
            trait_tokens: [B, 4, D]
        """
        pooled = spectra.mean(dim=1)
        tokens = []
        for group, mlp in zip(self.groups, self.group_mlps):
            values = pooled.new_zeros(pooled.size(0), len(group))
            for out_idx, src_idx in enumerate(group):
                if src_idx < pooled.size(1):
                    values[:, out_idx] = pooled[:, src_idx]
            tokens.append(mlp(values))
        return torch.stack(tokens, dim=1) + self.trait_type.to(dtype=spectra.dtype, device=spectra.device)


class SpectralBandStatTokenMixer(nn.Module):
    """Build band-group statistic tokens for MSI semantic retrieval.
    
    Args:
        spectra: Normalized MSI bands and optional spectral indices with shape [B, 36, C].
    
    Returns:
        Four tokens of shape [B, 4, D] for visible, red-edge, NIR, and SWIR evidence groups."""

    def __init__(self, embed_dim: int = 256, grid_size: int = 6, dropout: float = 0.05):
        super().__init__()
        self.grid_size = int(grid_size)
        self.groups = (
            (0, 1, 2),          # visible
            (3, 4, 5, 7),       # red-edge
            (6, 7, 12, 19),     # NIR + NDVI/NDRE
            (8, 9, 14, 18),     # SWIR + NBR/SWIR-NIR
        )
        stat_dim = 5
        self.group_mlps = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(len(group) * stat_dim),
                nn.Linear(len(group) * stat_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, embed_dim),
            )
            for group in self.groups
        ])
        self.group_type = nn.Parameter(torch.randn(1, len(self.groups), embed_dim) * 0.02)
        center = torch.tensor([14, 15, 20, 21], dtype=torch.long)
        self.register_buffer("center_indices", center, persistent=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, spectra: torch.Tensor) -> torch.Tensor:
        tokens = []
        center_idx = self.center_indices.to(device=spectra.device)
        center_idx = center_idx[center_idx < spectra.size(1)]
        if center_idx.numel() == 0:
            center_values = spectra.mean(dim=1)
        else:
            center_values = spectra.index_select(1, center_idx).mean(dim=1)
        pooled_mean = spectra.mean(dim=1)
        for group, mlp in zip(self.groups, self.group_mlps):
            values = spectra.new_zeros(spectra.size(0), spectra.size(1), len(group))
            center_group = spectra.new_zeros(spectra.size(0), len(group))
            group_mean = spectra.new_zeros(spectra.size(0), len(group))
            for out_idx, src_idx in enumerate(group):
                if src_idx < spectra.size(-1):
                    values[:, :, out_idx] = spectra[:, :, src_idx]
                    center_group[:, out_idx] = center_values[:, src_idx]
                    group_mean[:, out_idx] = pooled_mean[:, src_idx]
            mean = values.mean(dim=1)
            std = values.std(dim=1, unbiased=False)
            amin = values.amin(dim=1)
            amax = values.amax(dim=1)
            center_shift = center_group - group_mean
            stats = torch.cat([mean, std, center_group, center_shift, amax - amin], dim=-1)
            tokens.append(mlp(stats))
        return torch.stack(tokens, dim=1) + self.group_type.to(dtype=spectra.dtype, device=spectra.device)


class ForestMSISpectralSetEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        feature_dim: int = 512,
        pixel_embed_dim: int = 256,
        use_indices: bool = True,
        use_multiscale_conv: bool = True,
        decur_alpha_init: float = 0.20,
        decur_alpha_max: float = 0.35,
        perceiver_queries: int = 4,
        perceiver_layers: int = 2,
        perceiver_heads: int = 4,
        band_dropout: float = 0.02,
        index_dropout: float = 0.01,
        spectral_noise_std: float = 0.002,
        geo_augment_prob: float = 0.2,
        brightness_range: Tuple[float, float] = (0.95, 1.05),
        contrast_range: Tuple[float, float] = (0.98, 1.02),
        dropout: float = 0.05,
        num_level0: int = 4,
        num_family: int = 25,
        num_genus: int = 30,
        num_species: int = 50,
        use_text_contrastive: bool = False,
        checkpoint_path: Optional[str] = None,
        clip_model_name: str = "openai/clip-vit-base-patch16",
        local_files_only: bool = False,
        decur_checkpoint_path: str = DEFAULT_DECUR_MSI_CKPT,
        decur_train_mode: str = "lora",
        decur_resize_to: int = 224,
        decur_lora_r: int = 4,
        decur_lora_alpha: float = 8.0,
        decur_lora_dropout: float = 0.05,
        decur_lora_scope: str = "layer3_layer4",
        decur_load_pretrained: bool = True,
        use_decur_aux: bool = True,
        only_decur: bool = False,
        use_center_pool: bool = False,
        center_pool_strength: float = 0.35,
        center_pool_residual_scale: float = 0.15,
        use_center_input_prior: bool = False,
        center_input_strength: float = 0.12,
        use_center_token_dropout: bool = True,
        center_token_dropout: float = 0.12,
        use_encoder_geo: bool = False,
        return_multilevel_tokens: bool = False,
        use_trait_tokens: bool = False,
        use_band_stat_tokens: bool = False,
        input_norm: str = "clip_0_10000",
        decur_input_norm: str = "same",
        **_: object,
    ):
        super().__init__()
        if input_norm not in {"clip_0_10000", "raw", "ggt_minmax"}:
            raise ValueError(f"Unsupported MSI input_norm={input_norm}")
        if decur_input_norm not in {"same", "clip_0_10000", "raw", "ggt_minmax"}:
            raise ValueError(f"Unsupported MSI decur_input_norm={decur_input_norm}")
        self.in_channels = in_channels
        self.feature_dim = feature_dim
        self.global_dim = feature_dim
        self.input_norm = input_norm
        self.decur_input_norm = input_norm if decur_input_norm == "same" else decur_input_norm
        self.use_text_contrastive = use_text_contrastive
        self.use_decur_aux = use_decur_aux
        self.decur_load_pretrained = bool(decur_load_pretrained)
        self.only_decur = only_decur
        self.use_center_pool = use_center_pool
        self.use_center_input_prior = use_center_input_prior
        self.use_center_token_dropout = use_center_token_dropout
        self.return_multilevel_tokens = bool(return_multilevel_tokens)
        self.use_trait_tokens = bool(use_trait_tokens)
        self.use_band_stat_tokens = bool(use_band_stat_tokens)

        self.spectral_indices = SpectralIndices() if use_indices else None
        self.band_dropout = BandDropout(band_dropout, in_channels, index_dropout)
        self.spectral_noise = SpectralNoise(spectral_noise_std)
        self.geo_augment = GeometricAugment(geo_augment_prob)
        self.brightness_jitter = BrightnessContrastJitter(brightness_range, contrast_range)

        self.pixel_encoder = PixelSpectralEncoder(
            raw_channels=in_channels,
            index_channels=8 if use_indices else 0,
            embed_dim=pixel_embed_dim,
            dropout=dropout,
            use_multiscale_conv=use_multiscale_conv,
        )
        self.trait_mixer = SpectralTraitTokenMixer(pixel_embed_dim, dropout=dropout) if self.use_trait_tokens else None
        self.band_stat_mixer = (
            SpectralBandStatTokenMixer(pixel_embed_dim, grid_size=6, dropout=dropout)
            if self.use_band_stat_tokens else None
        )
        self.perceiver = PerceiverPooling(
            embed_dim=pixel_embed_dim,
            out_dim=feature_dim,
            num_queries=perceiver_queries,
            num_heads=perceiver_heads,
            num_layers=perceiver_layers,
            dropout=dropout,
        )
        self.center_token_dropout = (
            CenterAwareTokenDropout(grid_size=6, max_drop_prob=center_token_dropout, center_drop_prob=0.0)
            if use_center_token_dropout
            else None
        )
        self.pixel_token_proj = nn.Sequential(nn.LayerNorm(pixel_embed_dim), nn.Linear(pixel_embed_dim, feature_dim))
        self.center_pool = (
            CenterAwareSpectralPooling(pixel_embed_dim, feature_dim, grid_size=6, strength_init=center_pool_strength)
            if use_center_pool
            else None
        )
        if self.center_pool is not None:
            self.center_scale = nn.Parameter(torch.tensor(float(center_pool_residual_scale)))
        else:
            self.register_buffer("center_scale", torch.tensor(0.0), persistent=False)
        self.band_stat_proj = (
            nn.Sequential(nn.LayerNorm(pixel_embed_dim), nn.Linear(pixel_embed_dim, feature_dim))
            if self.use_band_stat_tokens
            else None
        )
        if self.band_stat_proj is not None:
            self.band_stat_scale = nn.Parameter(torch.tensor(0.10))
        else:
            self.register_buffer("band_stat_scale", torch.tensor(0.0), persistent=False)
        self.spectral_norm = nn.LayerNorm(feature_dim)
        self.center_input_prior = CenterWeightedPatchPrior(grid_size=6, strength_init=center_input_strength) if use_center_input_prior else None

        # ── Encoder-level geo injection (V3.2) ──
        self.use_encoder_geo = use_encoder_geo
        self.pixel_embed_dim = pixel_embed_dim
        self.geo_mlp: Optional[EncoderGeoMLP] = (
            EncoderGeoMLP(out_dim=pixel_embed_dim, hidden_dim=256, dropout=dropout, output_mode="bias")
            if use_encoder_geo else None
        )

        self.decur_branch = None
        if use_decur_aux:
            self.decur_branch = DeCURMSILoRAGlobalBranch(
                checkpoint_path=decur_checkpoint_path,
                out_dim=feature_dim,
                dropout=dropout,
                resize_to=decur_resize_to,
                lora_r=decur_lora_r,
                lora_alpha=decur_lora_alpha,
                lora_dropout=decur_lora_dropout,
                lora_scope=decur_lora_scope,
                load_pretrained=decur_load_pretrained,
            )
            self.decur_branch.configure_trainable(decur_train_mode)
        self.fusion = SpectralMainDeCURFusion(feature_dim, dropout, decur_alpha_init, decur_alpha_max)
        self.hierarchy_heads = HierarchyHeads(feature_dim, num_level0, num_family, num_genus, num_species)
        self.ggt_text_encoder = None
        if use_text_contrastive and checkpoint_path is not None:
            self._load_text_encoder(checkpoint_path, clip_model_name, local_files_only)
        self._init_weights()

        geo_tag = " +encoder_geo" if use_encoder_geo else ""
        trait_tag = " +trait_tokens" if self.use_trait_tokens else ""
        band_stat_tag = " +band_stat_tokens" if self.use_band_stat_tokens else ""
        norm_tags = {
            "clip_0_10000": "clip[0,10000]->[0,1]",
            "raw": "raw legacy",
            "ggt_minmax": "GGT per-batch channel minmax -> [-1,1]",
        }
        norm_tag = norm_tags[input_norm]
        decur_norm_tag = norm_tags[self.decur_input_norm]
        print(
            f"[MSI v7] PixelSpectral + Perceiver({perceiver_queries}q) + "
            f"DeCUR RN50-MS ({decur_train_mode}) input_norm={input_norm}({norm_tag}) "
            f"decur_input_norm={self.decur_input_norm}({decur_norm_tag}){geo_tag}{trait_tag}{band_stat_tag}"
        )

    @staticmethod
    def _raw_input(images: torch.Tensor) -> torch.Tensor:
        """Return raw MSI tensor [B, 12, H, W] with invalid values sanitized."""
        return torch.nan_to_num(images.squeeze(1), nan=0.0, posinf=10000.0, neginf=0.0)

    @staticmethod
    def _normalize_raw(x: torch.Tensor, norm: str) -> torch.Tensor:
        if norm == "raw":
            return x
        if norm == "clip_0_10000":
            return torch.clamp(x, 0.0, 10000.0) / 10000.0
        if norm == "ggt_minmax":
            min_val = x.amin(dim=(0, 2, 3), keepdim=True)
            max_val = x.amax(dim=(0, 2, 3), keepdim=True)
            normalized = (x - min_val) / (max_val - min_val + 1e-6)
            return 2.0 * normalized - 1.0
        raise ValueError(f"Unsupported MSI norm={norm}")

    def _clamp_normalized_input(self, x: torch.Tensor) -> torch.Tensor:
        """Keep the formal MSI path in [0, 1] after value-space augmentations."""
        if self.input_norm == "raw":
            return x
        return torch.clamp(x, 0.0, 1.0)

    def _init_weights(self) -> None:
        for m in self.pixel_token_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if self.band_stat_proj is not None:
            for m in self.band_stat_proj.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def _load_text_encoder(self, checkpoint_path: str, clip_model_name: str, local_files_only: bool) -> None:
        from third_party.geotreeclip.model_loading import load_geotreeclip_checkpoint

        ggt, _ = load_geotreeclip_checkpoint(
            checkpoint_path=checkpoint_path,
            device="cpu",
            in_channels=self.in_channels,
            temperature=0.07,
            clip_model_name=clip_model_name,
            local_files_only=local_files_only,
        )
        self.ggt_text_encoder = ggt.text_encoder
        for p in self.ggt_text_encoder.parameters():
            p.requires_grad_(False)
        del ggt

    def forward(
        self,
        images: torch.Tensor,
        text_data: Optional[List[Dict[str, str]]] = None,
        aux_data: Optional[List[Dict]] = None,
        img_mask: Optional[torch.Tensor] = None,
        aux_mask: Optional[torch.Tensor] = None,
        geo: Optional[torch.Tensor] = None,
        geo_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, _, _, h, w = images.shape
        device = images.device
        raw = self.geo_augment(self._raw_input(images))
        x = self._normalize_raw(raw, self.input_norm)
        flat = x.permute(0, 2, 3, 1).reshape(bsz, h * w, self.in_channels)
        flat = self._clamp_normalized_input(self.brightness_jitter(flat))
        raw_spatial = flat.reshape(bsz, h, w, self.in_channels).permute(0, 3, 1, 2)
        decur_spatial = raw_spatial if self.decur_input_norm == self.input_norm else self._normalize_raw(raw, self.decur_input_norm)

        spectra = self._clamp_normalized_input(self.spectral_noise(flat))
        if self.spectral_indices is not None:
            spectra = torch.cat([spectra, self.spectral_indices(spectra)], dim=-1)
        spectra = self.band_dropout(spectra)

        pixel_embeds = self.pixel_encoder(spectra)
        trait_tokens = None
        if self.trait_mixer is not None:
            trait_tokens = self.trait_mixer(spectra)
        band_stat_tokens = None
        if self.band_stat_mixer is not None:
            band_stat_tokens = self.band_stat_mixer(spectra)
        # V3.2: inject geo into pixel embeddings before PerceiverPooling so the
        # perceiver queries attend to geo-aware spectral features.
        if geo is not None and self.geo_mlp is not None:
            (geo_bias,) = self.geo_mlp(geo, geo_mask)  # (B, pixel_embed_dim)
            pixel_embeds = pixel_embeds + geo_bias.unsqueeze(1)
            if trait_tokens is not None:
                trait_tokens = trait_tokens + geo_bias.unsqueeze(1)
            if band_stat_tokens is not None:
                band_stat_tokens = band_stat_tokens + geo_bias.unsqueeze(1)
        center_prior_drop = 0.0
        if self.center_token_dropout is not None:
            pixel_embeds, dropped = self.center_token_dropout(pixel_embeds)
            center_prior_drop = dropped.detach().item()
        token_parts = [pixel_embeds]
        if trait_tokens is not None:
            token_parts.append(trait_tokens)
        if band_stat_tokens is not None:
            token_parts.append(band_stat_tokens)
        perceiver_tokens = torch.cat(token_parts, dim=1)
        spectral_global = self.perceiver(perceiver_tokens)
        center_weight_mean = 0.0
        if self.center_pool is not None:
            center_global, center_weights = self.center_pool(pixel_embeds)
            spectral_global = spectral_global + self.center_scale.clamp(0.0, 0.4) * center_global
            center_idx = torch.tensor([14, 15, 20, 21], device=device)
            center_weight_mean = center_weights.index_select(1, center_idx).sum(dim=1).mean().detach().item()
        band_stat_scale = raw.new_tensor(0.0)
        if band_stat_tokens is not None and self.band_stat_proj is not None:
            band_stat_global = self.band_stat_proj(band_stat_tokens.mean(dim=1))
            band_stat_scale = self.band_stat_scale.clamp(0.0, 0.30)
            spectral_global = spectral_global + band_stat_scale * band_stat_global
        spectral_global = self.spectral_norm(spectral_global)
        tokens = self.pixel_token_proj(perceiver_tokens)
        early_tokens = self.pixel_token_proj(pixel_embeds) if self.return_multilevel_tokens else None
        mid_tokens = (
            self.pixel_token_proj(torch.cat([x for x in (trait_tokens, band_stat_tokens) if x is not None], dim=1))
            if self.return_multilevel_tokens and (trait_tokens is not None or band_stat_tokens is not None)
            else None
        )
        trait_token_count = 0 if trait_tokens is None else int(trait_tokens.size(1))
        band_stat_token_count = 0 if band_stat_tokens is None else int(band_stat_tokens.size(1))

        if self.decur_branch is not None:
            decur_input = self.center_input_prior(decur_spatial) if self.center_input_prior is not None else decur_spatial
            decur_global = self.decur_branch(decur_input)
        else:
            decur_global = torch.zeros_like(spectral_global)

        if self.only_decur:
            fused_global = self.fusion.final_norm(decur_global)
            decur_scale = torch.ones(bsz, 1, device=device)
        else:
            fused_global, decur_scale = self.fusion(spectral_global, decur_global)

        logits = self.hierarchy_heads(fused_global)
        out = {
            "global_feature": fused_global,
            "tokens": tokens,
            "attention_mask": torch.ones(bsz, tokens.size(1), device=device),
            "modality": "msi",
            "aux_feature": decur_global,
            "spectral_feature": spectral_global,
            "decur_feature": decur_global,
            "trait_token_count": trait_token_count,
            "band_stat_token_count": band_stat_token_count,
            "logits": logits,
            "decur_alpha": decur_scale.mean().detach().item(),
            "fusion_residual_scale": decur_scale.mean().detach().item(),
            "center_weight_mean": center_weight_mean,
            "center_pool_scale": self.center_scale.detach(),
            "band_stat_scale": band_stat_scale.detach(),
            "center_prior_drop": center_prior_drop,
        }
        if early_tokens is not None:
            out["early_tokens"] = early_tokens
            out["early_tokens_native"] = pixel_embeds
        if mid_tokens is not None:
            out["mid_tokens"] = mid_tokens
            out["mid_tokens_native"] = torch.cat([x for x in (trait_tokens, band_stat_tokens) if x is not None], dim=1)
        return out

    def forward_contrastive(self, images, text_data, aux_data=None, img_mask=None, aux_mask=None):
        out = self.forward(images, text_data, aux_data, img_mask, aux_mask)
        if self.ggt_text_encoder is not None:
            with torch.no_grad():
                out["text_features"] = self.ggt_text_encoder(text_data)
        else:
            out["text_features"] = torch.zeros(out["global_feature"].size(0), self.feature_dim, device=out["global_feature"].device)
        return out

    @staticmethod
    def _count_module_params(module: Optional[nn.Module]) -> Dict[str, float]:
        if module is None:
            return {"total": 0, "trainable": 0, "trainable_ratio": 0.0}
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "trainable_ratio": (trainable / total * 100.0) if total else 0.0}

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        return {
            "pixel_encoder": self._count_module_params(self.pixel_encoder),
            "perceiver": self._count_module_params(self.perceiver),
            "center_pool": self._count_module_params(self.center_pool),
            "center_token_dropout": self._count_module_params(self.center_token_dropout),
            "center_input_prior": self._count_module_params(self.center_input_prior),
            "spectral_norm": self._count_module_params(self.spectral_norm),
            "trait_mixer": self._count_module_params(self.trait_mixer),
            "band_stat_mixer": self._count_module_params(self.band_stat_mixer),
            "pixel_token_proj": self._count_module_params(self.pixel_token_proj),
            "decur_branch": self._count_module_params(self.decur_branch),
            "fusion": self._count_module_params(self.fusion),
            "hierarchy_heads": self._count_module_params(self.hierarchy_heads),
        }

    def parameter_groups(self, base_lr: float, head_lr: Optional[float] = None, backbone_lr: Optional[float] = None):
        head_lr = head_lr or base_lr
        backbone_lr = backbone_lr or base_lr
        groups = [
            {"params": [], "lr": backbone_lr, "name": "decur_lora"},
            {"params": [], "lr": base_lr, "name": "spectral_and_fusion"},
            {"params": [], "lr": head_lr, "name": "heads"},
        ]
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("hierarchy_heads."):
                groups[2]["params"].append(param)
            elif name.startswith("decur_branch."):
                groups[0]["params"].append(param)
            else:
                groups[1]["params"].append(param)
        return [g for g in groups if g["params"]]
