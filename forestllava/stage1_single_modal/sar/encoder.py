"""
ForestCLIPSAREncoder.

Final-candidate SAR encoder for tiny 6x6 VV/VH patches:
  - EfficientNet-B0 backbone aligned with the strongest SAR CNN baseline.
  - Baseline-compatible SAR input normalization: clip [-25, 5] dB -> [0, 1].
  - Stable bicubic resize by default; learned resize is kept as an ablation.
  - Optional SAR prior / learned resize / DeCUR paths are kept as ablations, not
    the default path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0, resnet50

from forestllava.common.model.common_resizer import ProgressiveLearnedResizer, _finite
from forestllava.common.model.center_prior import CenterAwareSpatialDropout, CenterAwareTokenPooling
from forestllava.common.model.encoder_geo_mlp import EncoderGeoMLP
from forestllava.common.model.hierarchy_heads import HierarchyHeads
from forestllava.stage1_single_modal.msi.spectral_set_encoder import LoRAConv2d


DEFAULT_EFFB0_SAR_CKPT = "checkpoints/stage1/baselines/sar_warmstart.pth"


def _build_efficientnet_b0_2ch(random_init: bool = False) -> nn.Module:
    """Build EfficientNet-B0 with a VV/VH SAR stem."""
    model = efficientnet_b0(weights=None if random_init else EfficientNet_B0_Weights.IMAGENET1K_V1)
    old_conv = model.features[0][0]
    new_conv = nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1, bias=False)
    with torch.no_grad():
        w_old = old_conv.weight
        # Match the strongest EfficientNet SAR baseline exactly: reuse the
        # first two ImageNet stem channels for VV/VH instead of averaging them.
        new_conv.weight[:, 0] = w_old[:, 0]
        new_conv.weight[:, 1] = w_old[:, 1]
    model.features[0][0] = new_conv
    model.classifier = nn.Identity()
    return model


EFFNET_B0_FEATURE_DIM = 1280


class BaselineSARInputNorm(nn.Module):
    """SAR preprocessing aligned with the strongest EffNet-B0 SAR baseline.

    Input is raw VV/VH dB-like values [B, 2, H, W].  The baseline clips to
    [-25, 5] and linearly maps to [0, 1] before resizing to 224.
    """

    def __init__(self, db_min: float = -25.0, db_max: float = 5.0):
        super().__init__()
        self.db_min = db_min
        self.db_max = db_max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x, self.db_min, self.db_max)
        return (x - self.db_min) / (self.db_max - self.db_min)


class SARPriorAdapter(nn.Module):
    """Small residual adapter from VV/VH polarimetric statistics."""

    def __init__(
        self,
        feature_dim: int = 1280,
        hidden_dim: int = 192,
        gate_init: float = -1.8,
        center_weighted: bool = True,
    ):
        super().__init__()
        self.center_weighted = center_weighted
        self.prior_mlp = nn.Sequential(
            nn.LayerNorm(10),
            nn.Linear(10, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, max(64, feature_dim // 8)),
            nn.GELU(),
            nn.Linear(max(64, feature_dim // 8), 1),
        )
        self.scale = nn.Parameter(torch.tensor(0.12))
        nn.init.constant_(self.gate[-1].bias, gate_init)
        for m in self.prior_mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _center_weights(raw_input: torch.Tensor) -> torch.Tensor:
        h, w = raw_input.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(h, device=raw_input.device), torch.arange(w, device=raw_input.device), indexing="ij")
        center_y = (h - 1) / 2.0
        center_x = (w - 1) / 2.0
        dist = torch.sqrt((yy.float() - center_y) ** 2 + (xx.float() - center_x) ** 2)
        sigma = max(h, w) / 3.0
        weights = torch.exp(-(dist ** 2) / (2 * sigma * sigma))
        weights = weights / weights.sum().clamp_min(1e-6)
        return weights.view(1, 1, h, w)

    def _stats(self, raw_input: torch.Tensor) -> torch.Tensor:
        vv = raw_input[:, 0:1]
        vh = raw_input[:, 1:2]
        eps = 1e-6
        ratio = vh / (vv.abs() + eps)
        diff = vv - vh
        summ = vv + vh
        weights = self._center_weights(raw_input).to(raw_input.dtype) if self.center_weighted else None
        feats = []
        for x in (vv, vh, ratio, diff, summ):
            if weights is None:
                mean = x.mean(dim=(2, 3))
                std = x.std(dim=(2, 3), unbiased=False)
            else:
                mean = (x * weights).sum(dim=(2, 3))
                var = ((x - mean.view(-1, 1, 1, 1)) ** 2 * weights).sum(dim=(2, 3))
                std = torch.sqrt(var.clamp_min(1e-8))
            feats.append(mean)
            feats.append(std)
        return torch.cat(feats, dim=1)

    def forward(self, global_feature: torch.Tensor, raw_input: torch.Tensor) -> torch.Tensor:
        prior = self.prior_mlp(_finite(self._stats(raw_input), clamp=8.0))
        gate = torch.sigmoid(self.gate(torch.cat([global_feature, prior], dim=-1)))
        return global_feature + self.scale.clamp(0.0, 0.4) * gate * prior


class SimpleSAREncoder(nn.Module):
    """Minimal CNN operating directly on 6×6 pixels — no upsampling, no ImageNet backbone.

    The 6×6 patch has only 36 real VV/VH measurements.  A 37× resize to 224²
    creates 50,000+ interpolated pixels with no new information.  This encoder
    extracts per-channel statistics and a few conv features at native resolution.
    """

    def __init__(self, feature_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.conv = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(4, 8),
            nn.GELU(),
            nn.AvgPool2d(2),                     # [B, 8, 3, 3]
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),             # [B, 16, 1, 1]
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(16 + 4),
            nn.Linear(16 + 4, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 2, 6, 6]"""
        conv_feat = self.conv(x).flatten(1)                     # [B, 16]
        stats = torch.cat([
            x.mean(dim=(2, 3)),                                 # [B, 2] per-channel mean
            x.std(dim=(2, 3), unbiased=False),                  # [B, 2] per-channel std
        ], dim=1)                                               # [B, 4]
        return self.proj(torch.cat([conv_feat, stats], dim=1))  # [B, feature_dim]


DEFAULT_DECUR_SAR_CKPT = "artifacts/pretrained/DeCUR/rn50_ssl4eo-s12_sar_decur_ep100.pth"


class DeCURSAREncoder(nn.Module):
    """DeCUR RN50-SAR pretrained backbone with Conv2d LoRA on layer3+4.

    Pretrained on SSL4EO-S12 Sentinel-1 imagery. Mirrors the MSI DeCUR branch:
    domain-specific pretrained weights + lightweight LoRA adaptation.
    """

    def __init__(
        self,
        checkpoint_path: str = DEFAULT_DECUR_SAR_CKPT,
        out_dim: int = 512,
        dropout: float = 0.05,
        resize_to: int = 224,
        lora_r: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.05,
    ):
        super().__init__()
        self.resize_to = resize_to
        self.lora_r = lora_r

        backbone = resnet50(weights=None)
        backbone.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]
        state_dict = {k.replace("module.backbone_1.", "").replace("module.", ""): v
                      for k, v in state_dict.items()}
        msg = backbone.load_state_dict(state_dict, strict=False)
        self.load_report = {"missing": list(msg.missing_keys), "unexpected": list(msg.unexpected_keys)}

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
        for m in self.proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def inject_lora(self) -> list:
        """Inject Conv2d LoRA into layer3+layer4 conv layers."""
        injected = []
        for layer_name in ("layer3", "layer4"):
            layer = getattr(self, layer_name)
            for full_name, module in list(layer.named_modules()):
                if not isinstance(module, nn.Conv2d):
                    continue
                if not full_name.endswith(("conv1", "conv2", "conv3", "downsample.0")):
                    continue
                lora_mod = LoRAConv2d(module, r=self.lora_r, alpha=self.lora_r * 2, dropout=0.05)
                parent = layer
                parts = full_name.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], lora_mod)
                injected.append(f"{layer_name}.{full_name}")
        return injected

    def configure_trainable(self, mode: str = "lora"):
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.proj.parameters():
            p.requires_grad_(True)
        if mode == "lora":
            self.inject_lora()
            for n, p in self.named_parameters():
                if "lora_A" in n or "lora_B" in n:
                    p.requires_grad_(True)
        elif mode == "full":
            for p in self.parameters():
                p.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.resize_to, self.resize_to):
            x = F.interpolate(x, size=(self.resize_to, self.resize_to), mode="bilinear", align_corners=False)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.proj(torch.flatten(x, 1))


class ForestCLIPSAREncoder(nn.Module):
    def __init__(
        self,
        feature_dim: int = 1280,
        mid_channels: int = 256,
        dropout: float = 0.15,
        num_level0: int = 4,
        num_family: int = 23,
        num_genus: int = 37,
        num_species: int = 50,
        use_text_contrastive: bool = False,
        resize_to: int = 224,
        ggt_checkpoint_path: str = "artifacts/pretrained/GGTClip/GGT_6M.pth",
        clip_model_name: str = "artifacts/pretrained/CLIP/clip-vit-base-patch16",
        local_files_only: bool = True,
        use_learned_resize: Optional[bool] = False,
        use_speckle_norm: bool = True,
        use_sar_prior: bool = False,
        center_weighted_prior: bool = True,
        use_center_spatial_dropout: bool = True,
        center_spatial_dropout: float = 0.05,
        resize_mode: str = "bicubic",
        train_rotate90: bool = False,
        rotate_after_resize: bool = False,
        baseline_feature_projector: bool = False,
        init_from_effb0_baseline: Optional[str] = None,
        use_simple_cnn: bool = False,
        simple_cnn_dim: int = 128,
        use_decur_sar: bool = False,
        decur_sar_out_dim: int = 512,
        decur_lora_r: int = 4,
        decur_train_mode: str = "lora",
        use_center_pool: bool = False,
        center_pool_strength: float = 0.16,
        center_pool_residual_scale: float = 0.035,
        use_encoder_geo: bool = False,
        return_multilevel_tokens: bool = False,
        random_effb0_init: bool = False,
        **_: object,
    ):
        super().__init__()
        if sum([use_simple_cnn, use_decur_sar]) > 1:
            raise ValueError("Only one of use_simple_cnn / use_decur_sar may be set.")
        if random_effb0_init and (init_from_effb0_baseline or use_simple_cnn or use_decur_sar):
            raise ValueError("Random initialization requires a clean EfficientNet-B0")
        self.random_effb0_init = random_effb0_init
        self.use_simple_cnn = use_simple_cnn
        self.use_decur_sar = use_decur_sar
        self.use_text_contrastive = use_text_contrastive
        self.resize_to = resize_to
        self.return_multilevel_tokens = bool(return_multilevel_tokens)
        if resize_mode not in {"bicubic", "bilinear"}:
            raise ValueError(f"Unsupported SAR resize_mode={resize_mode}")
        self.resize_mode = resize_mode
        self.train_rotate90 = bool(train_rotate90)
        self.rotate_after_resize = bool(rotate_after_resize)
        self.baseline_feature_projector = bool(baseline_feature_projector)

        if use_simple_cnn:
            self._build_simple_cnn(simple_cnn_dim, dropout, num_level0, num_family, num_genus, num_species)
        elif use_decur_sar:
            self._build_decur_sar(decur_sar_out_dim, decur_lora_r, decur_train_mode, dropout,
                                  num_level0, num_family, num_genus, num_species,
                                  resize_to=resize_to)
        else:
            self._build_effnet(feature_dim, dropout, use_speckle_norm, use_sar_prior,
                               center_weighted_prior, use_center_spatial_dropout,
                               center_spatial_dropout, use_learned_resize, resize_to,
                               num_level0, num_family, num_genus, num_species,
                               init_ckpt=init_from_effb0_baseline,
                               use_center_pool=use_center_pool,
                               center_pool_strength=center_pool_strength,
                               center_pool_residual_scale=center_pool_residual_scale,
                               use_encoder_geo=use_encoder_geo)

        self.ggt_text_encoder = None
        self.text_proj = None
        self.native_alpha = None
        if use_text_contrastive:
            self._load_text_encoder(ggt_checkpoint_path, clip_model_name, local_files_only)

    def _build_simple_cnn(self, dim, dropout, *nc):
        self.feature_dim = feature_dim_fused = 512
        self.global_dim = feature_dim_fused
        _backbone_dim = dim
        self.simple_encoder = SimpleSAREncoder(feature_dim=_backbone_dim, dropout=dropout)
        self._simplenn_proj = nn.Linear(_backbone_dim, feature_dim_fused) if _backbone_dim != feature_dim_fused else nn.Identity()
        self.features = None; self.pool = None; self.dropout = nn.Identity()
        self.input_norm = nn.Identity(); self.center_spatial_dropout = None
        self.learned_resizer = None; self.prior_adapter = None
        self.decur_encoder = None
        self.hierarchy_heads = HierarchyHeads(feature_dim_fused, *nc)
        total = sum(p.numel() for p in self.parameters())
        print(f"[SAR v7] SimpleCNN (6×6 native) backbone_dim={_backbone_dim} fused_dim={feature_dim_fused} params={total:,}")

    def _build_decur_sar(self, out_dim, lora_r, train_mode, dropout, *nc_args, resize_to=224):
        self.feature_dim = out_dim
        self.global_dim = out_dim
        self.decur_encoder = DeCURSAREncoder(
            out_dim=out_dim, dropout=dropout, resize_to=resize_to, lora_r=lora_r,
        )
        self.decur_encoder.configure_trainable(train_mode)
        self.features = None; self.pool = None
        self.dropout = nn.Identity(); self.simple_encoder = None
        self.input_norm = nn.Identity(); self.center_spatial_dropout = None
        self.learned_resizer = None; self.prior_adapter = None
        n0, nf, ng, ns = nc_args
        self.hierarchy_heads = HierarchyHeads(out_dim, n0, nf, ng, ns)
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[SAR v7] DeCUR-SAR (SSL4EO-S12 pretrained) + LoRA r={lora_r} "
              f"dim={out_dim} params={total:,} trainable={trainable:,} "
              f"load_report={self.decur_encoder.load_report}")

    def _build_effnet(self, feature_dim, dropout, use_speckle_norm, use_sar_prior,
                      center_weighted_prior, use_center_spatial_dropout,
                      center_spatial_dropout, use_learned_resize, resize_to, *nc,
                      init_ckpt=None, use_center_pool=False,
                      center_pool_strength=0.16, center_pool_residual_scale=0.035,
                      use_encoder_geo=False):
        self.feature_dim = feature_dim
        self.global_dim = feature_dim
        self.backbone_dim = EFFNET_B0_FEATURE_DIM
        self.use_encoder_geo = use_encoder_geo
        self.simple_encoder = None; self.decur_encoder = None
        self.input_norm = BaselineSARInputNorm() if use_speckle_norm else nn.Identity()
        self.center_spatial_dropout = (
            CenterAwareSpatialDropout(max_drop_prob=center_spatial_dropout, center_drop_prob=0.0)
            if use_center_spatial_dropout else None
        )
        self.learned_resizer = (
            ProgressiveLearnedResizer(in_channels=2, hidden_dim=48, out_size=resize_to, input_size=6)
            if use_learned_resize else None
        )
        backbone = _build_efficientnet_b0_2ch(self.random_effb0_init)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.structure_pool = nn.AdaptiveAvgPool2d((3, 3))
        self.mid_structure_pool = nn.AdaptiveAvgPool2d((3, 3))
        self.dropout = nn.Dropout(dropout)
        self.center_pool = (
            CenterAwareTokenPooling(
                token_dim=self.backbone_dim,
                out_dim=feature_dim,
                grid_size=7,
                strength_init=center_pool_strength,
            )
            if use_center_pool
            else None
        )
        if self.center_pool is not None:
            self.center_scale = nn.Parameter(torch.tensor(float(center_pool_residual_scale)))
            self.center_norm = nn.LayerNorm(feature_dim)
        else:
            self.register_buffer("center_scale", torch.tensor(0.0), persistent=False)
            self.center_norm = nn.Identity()
        if self.baseline_feature_projector and feature_dim != self.backbone_dim:
            # Match BASE-SAR-EFFB0 text-aligned adapter: a single trainable
            # Linear(1280, 512) before image+geo fusion, without extra LayerNorm.
            self.effnet_feature_proj = nn.Linear(self.backbone_dim, feature_dim)
        else:
            self.effnet_feature_proj = (
                nn.Sequential(
                    nn.LayerNorm(self.backbone_dim),
                    nn.Linear(self.backbone_dim, feature_dim),
                )
                if feature_dim != self.backbone_dim
                else nn.Identity()
            )
        self.effnet_token_proj = (
            nn.Sequential(
                nn.LayerNorm(self.backbone_dim),
                nn.Linear(self.backbone_dim, feature_dim),
            )
            if feature_dim != self.backbone_dim
            else nn.Identity()
        )
        self.effnet_mid_token_proj = nn.Sequential(
            nn.LayerNorm(80),
            nn.Linear(80, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
        )
        for module in self.effnet_mid_token_proj.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.prior_adapter = SARPriorAdapter(feature_dim=self.backbone_dim, center_weighted=center_weighted_prior) if use_sar_prior else None

        # ── Encoder-level geo injection (V3.2) ──
        # Injected after features[4] (80ch) so unfrozen features[5-7] process geo-aware features.
        self.geo_mlp: Optional[EncoderGeoMLP] = (
            EncoderGeoMLP(out_dim=80, hidden_dim=128, dropout=dropout, output_mode="film")
            if use_encoder_geo else None
        )

        self.hierarchy_heads = HierarchyHeads(feature_dim, *nc)
        if init_ckpt:
            self.load_effb0_baseline(init_ckpt)
        center_tag = " +center_pool" if use_center_pool else ""
        geo_tag = " +encoder_geo" if use_encoder_geo else ""
        resize_tag = "learned" if use_learned_resize else self.resize_mode
        projector_tag = "baseline_linear" if self.baseline_feature_projector else "ln_linear"
        print(
            f"[SAR v7] EffNet-B0-2ch dim={feature_dim} "
            f"baseline_input_norm={use_speckle_norm} sar_prior={use_sar_prior} "
            f"resize={resize_tag} rotate90={self.train_rotate90} "
            f"rotate_after_resize={self.rotate_after_resize} "
            f"feature_projector={projector_tag}{center_tag}{geo_tag}"
        )

    def load_effb0_baseline(self, ckpt_path: str) -> None:
        """Warm-start from the strongest EfficientNet-B0 SAR baseline.

        The baseline model stores keys under ``backbone.features`` and
        ``heads``.  ForestCLIP SAR v7 uses the same EfficientNet feature shape
        and a compatible HierarchyHeads wrapper, so both backbone and heads can
        be copied exactly when class counts match.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        remapped = {}
        current_state = self.state_dict()
        for key, value in state.items():
            if key.startswith("backbone.features."):
                new_key = key.replace("backbone.features.", "features.", 1)
            elif key.startswith("heads."):
                new_key = key.replace("heads.", "hierarchy_heads.heads.", 1)
            else:
                continue
            if new_key in current_state and current_state[new_key].shape == value.shape:
                remapped[new_key] = value
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        loaded = len(remapped) - len(unexpected)
        loaded_backbone = sum(k.startswith("features.") for k in remapped)
        loaded_heads = sum(k.startswith("hierarchy_heads.") for k in remapped)
        print(
            f"[SAR v7] loaded EffNet SAR baseline from {ckpt_path} "
            f"({loaded} tensors: backbone={loaded_backbone}, heads={loaded_heads})"
        )
        if missing:
            print(f"[SAR v7] missing tensors after warm start: {len(missing)}")

    def _load_text_encoder(self, ggt_path: str, clip_model: str, local_only: bool) -> None:
        from third_party.geotreeclip.model_loading import load_geotreeclip_checkpoint

        ggt, _ = load_geotreeclip_checkpoint(
            checkpoint_path=ggt_path,
            device="cpu",
            in_channels=12,
            temperature=0.07,
            clip_model_name=clip_model,
            local_files_only=local_only,
        )
        self.ggt_text_encoder = ggt.text_encoder
        for p in self.ggt_text_encoder.parameters():
            p.requires_grad_(False)
        self.text_proj = nn.Linear(512, self.feature_dim) if self.feature_dim != 512 else nn.Identity()
        del ggt

    def _prepare_input(self, images):
        raw = torch.nan_to_num(images.squeeze(1), nan=0.0, posinf=1.0, neginf=-1.0)
        raw = _finite(raw, clamp=40.0)
        if self.training and self.train_rotate90 and not self.rotate_after_resize:
            k = torch.randint(0, 4, (), device=raw.device).item()
            if k:
                raw = torch.rot90(raw, k, dims=(-2, -1))
        center_spatial_drop = raw.new_tensor(0.0)
        if self.center_spatial_dropout is not None:
            raw_for_model, center_spatial_drop = self.center_spatial_dropout(raw)
        else:
            raw_for_model = raw
        if self.use_simple_cnn:
            return raw, raw_for_model, center_spatial_drop
        if self.use_decur_sar:
            x = _finite(raw_for_model, clamp=5.0)
            x = F.interpolate(
                x,
                size=(self.resize_to, self.resize_to),
                mode=self.resize_mode,
                align_corners=False,
                antialias=True,
            )
            return raw, _finite(x, clamp=5.0), center_spatial_drop
        x = self.input_norm(raw_for_model)
        x = _finite(x, clamp=5.0)
        if self.learned_resizer is not None:
            x = self.learned_resizer(x)
        else:
            x = F.interpolate(
                x,
                size=(self.resize_to, self.resize_to),
                mode=self.resize_mode,
                align_corners=False,
                antialias=True,
            )
        if self.training and self.train_rotate90 and self.rotate_after_resize:
            k = torch.randint(0, 4, (), device=x.device).item()
            if k:
                x = torch.rot90(x, k, dims=(-2, -1))
        return raw, _finite(x, clamp=5.0), center_spatial_drop

    def forward(self, images, text_data=None, aux_data=None, img_mask=None, aux_mask=None, geo=None, geo_mask=None):
        bsz = images.shape[0]
        device = images.device
        raw, x, center_spatial_drop = self._prepare_input(images)
        if self.use_simple_cnn:
            gf = self.simple_encoder(x)
            gf = self._simplenn_proj(gf)
        elif self.use_decur_sar:
            gf = self.decur_encoder(x)
        else:
            # V3.2: inject geo FiLM after features[4] (80ch) so the unfrozen
            # features[5-7] blocks process geo-aware feature maps.
            mid_map = self.features[:5](x)                         # features[0]..[4] → 80ch
            if self.use_encoder_geo and geo is not None and self.geo_mlp is not None:
                gamma, beta = self.geo_mlp(geo, geo_mask)        # each (B, 80)
                mid_map = (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) * mid_map + beta.unsqueeze(-1).unsqueeze(-1)
            x = self.features[5:](mid_map)                         # features[5]..[8] → 1280ch
            feat_map = x
            gf = self.pool(feat_map).flatten(1)
            gf = self.dropout(gf)
            if self.prior_adapter is not None:
                gf = self.prior_adapter(gf, raw)
            tokens = self.structure_pool(feat_map).flatten(2).transpose(1, 2)
            gf = self.effnet_feature_proj(gf)
            center_pool_mean = x.new_tensor(0.0)
            center_pool_scale = x.new_tensor(0.0)
            if self.center_pool is not None:
                center_tokens = F.adaptive_avg_pool2d(feat_map, (7, 7)).flatten(2).transpose(1, 2)
                center_feat, center_weights = self.center_pool(center_tokens)
                center_pool_scale = self.center_scale.clamp(0.0, 0.12)
                gf = self.center_norm(gf + center_pool_scale * center_feat)
                center_pool_mean = center_weights.mean().detach()
            tokens = self.effnet_token_proj(tokens)
            tokens = self.dropout(tokens)
            if self.return_multilevel_tokens:
                mid_tokens_native = self.mid_structure_pool(mid_map).flatten(2).transpose(1, 2)
                mid_tokens = self.dropout(self.effnet_mid_token_proj(mid_tokens_native))
            else:
                mid_tokens_native = None
                mid_tokens = None
        if self.use_simple_cnn or self.use_decur_sar:
            center_pool_mean = images.new_tensor(0.0)
            center_pool_scale = images.new_tensor(0.0)
        logits = self.hierarchy_heads(gf)
        if self.use_simple_cnn or self.use_decur_sar:
            tokens = torch.zeros(bsz, 0, self.feature_dim, device=device)
            mid_tokens = None
            mid_tokens_native = None
        out = {
            "global_feature": gf,
            "tokens": tokens,
            "attention_mask": torch.ones(bsz, tokens.size(1), device=device),
            "modality": "sar",
            "aux_feature": torch.zeros(bsz, self.feature_dim, device=device),
            "logits": logits,
            "center_spatial_drop": center_spatial_drop.detach(),
            "center_pool_mean": center_pool_mean.detach(),
            "center_pool_scale": center_pool_scale.detach(),
        }
        if mid_tokens is not None:
            out["mid_tokens"] = mid_tokens
        if mid_tokens_native is not None:
            out["mid_tokens_native"] = mid_tokens_native
        return out

    def forward_contrastive(self, images, text_data, aux_data=None, img_mask=None, aux_mask=None):
        out = self.forward(images, text_data, aux_data, img_mask, aux_mask)
        if self.ggt_text_encoder is not None:
            with torch.no_grad():
                text_features = self.ggt_text_encoder(text_data)
            out["text_features"] = self.text_proj(text_features) if self.text_proj is not None else text_features
        else:
            out["text_features"] = torch.zeros(
                out["global_feature"].size(0),
                self.feature_dim,
                device=out["global_feature"].device,
            )
        return out

    def trainable_param_info(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"{trainable:,} / {total:,} ({trainable / total * 100:.1f}%)"

    @staticmethod
    def _count_module_params(module: Optional[nn.Module]) -> dict:
        if module is None:
            return {"total": 0, "trainable": 0, "trainable_ratio": 0.0}
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "trainable_ratio": round(trainable / total * 100.0, 4) if total else 0.0,
        }

    def parameter_breakdown(self) -> dict:
        """Return module-level parameter counts for full/ablation comparison."""
        if self.use_simple_cnn:
            parts = {
                "simple_encoder": self._count_module_params(self.simple_encoder),
                "hierarchy_heads": self._count_module_params(self.hierarchy_heads),
            }
        elif self.use_decur_sar:
            parts = {
                "decur_encoder": self._count_module_params(self.decur_encoder),
                "hierarchy_heads": self._count_module_params(self.hierarchy_heads),
            }
        else:
            parts = {
                "speckle_norm": self._count_module_params(self.input_norm),
                "center_spatial_dropout": self._count_module_params(self.center_spatial_dropout),
                "learned_resizer": self._count_module_params(self.learned_resizer),
                "efficientnet_features": self._count_module_params(self.features),
                "sar_prior_adapter": self._count_module_params(self.prior_adapter),
                "center_pool": self._count_module_params(self.center_pool),
                "effnet_feature_proj": self._count_module_params(self.effnet_feature_proj),
                "effnet_token_proj": self._count_module_params(self.effnet_token_proj),
                "effnet_mid_token_proj": self._count_module_params(self.effnet_mid_token_proj),
                "hierarchy_heads": self._count_module_params(self.hierarchy_heads),
                "text_encoder": self._count_module_params(self.ggt_text_encoder),
                "text_proj": self._count_module_params(self.text_proj),
            }
        parts["total"] = {
            "total": sum(v["total"] for k, v in parts.items() if k != "total"),
            "trainable": sum(v["trainable"] for k, v in parts.items() if k != "total"),
        }
        parts["total"]["trainable_ratio"] = round(
            parts["total"]["trainable"] / parts["total"]["total"] * 100.0, 4
        ) if parts["total"]["total"] else 0.0
        return parts

    def set_train_stage(self, stage: int = 1) -> None:
        return None

    def parameter_groups(self, base_lr: float, head_lr: float = None, backbone_lr: float = None):
        head_lr = head_lr or base_lr
        backbone_lr = backbone_lr or base_lr
        groups = [
            {"params": [], "lr": backbone_lr, "name": "backbone"},
            {"params": [], "lr": base_lr, "name": "adapters"},
            {"params": [], "lr": head_lr, "name": "heads"},
        ]
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("hierarchy_heads."):
                groups[2]["params"].append(param)
            elif name.startswith(("features.", "simple_encoder.", "decur_encoder.")):
                groups[0]["params"].append(param)
            else:
                groups[1]["params"].append(param)
        return [g for g in groups if g["params"]]
