"""
ForestOpticalCLIPAdapter — RGB/NIR split architecture.

  Main (spatial):  RGB 3ch → RemoteCLIP ViT-L/14 + LoRA r=16
                   Pure pretrained weights, no conv1 expansion.
  Aux  (spectral): NIR 1ch → CNN @ native resolution → NIR structural descriptor
  Fusion:          rgb_feat + α × σ(gate([rgb, nir])) × Δ(nir)

The two branches consume *disjoint* channel subsets (RGB vs NIR),
so the gate receives genuinely complementary information.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from forestllava.common.model.center_prior import CenterAwareTokenDropout
from forestllava.common.model.encoder_geo_mlp import EncoderGeoMLP
from forestllava.common.model.hierarchy_heads import HierarchyHeads
from forestllava.stage1_single_modal.optical.patch_alignment import PatchAlignedPad

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# ImageNet-style stats for per-image NIR normalization
IMAGENET_MEAN_RGB = (0.485, 0.456, 0.406)
IMAGENET_STD_RGB = (0.229, 0.224, 0.225)


def _finite(x: torch.Tensor, clamp: float = 8.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=clamp, neginf=-clamp).clamp(-clamp, clamp)


# ═══════════════════════════════════════════════════════════════════════════════
# NIR Encoder — small ResNet backbone, single-channel, native resolution
# ═══════════════════════════════════════════════════════════════════════════════

class NIRResBlock(nn.Module):
    """Pre-activation ResBlock with optional stride and channel expansion."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.skip = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.gelu(self.bn1(x))
        x = self.conv1(x)
        x = F.gelu(self.bn2(x))
        x = self.conv2(x)
        return x + residual


class NIREncoder(nn.Module):
    """Small ResNet encoder for single-channel NIR vegetation structure.

    Architecture:
      stem:   Conv 7×7 s2 → 64ch
      stage1: NIRResBlock × 2, 64ch,  no downsample
      stage2: NIRResBlock × 2, 128ch, ↓2
      stage3: NIRResBlock × 2, 256ch, ↓2
      head:   AdaptiveAvgPool → 256→768 MLP

    ~500 K params.  Residual connections ensure the gate can still
    receive useful signal even when NIR SNR is low.
    """

    def __init__(self, feature_dim: int = 768, hidden_dim: int = 64, in_channels: int = 1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(int(in_channels), hidden_dim, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(hidden_dim),
        )

        self.stage1 = nn.Sequential(
            NIRResBlock(hidden_dim, hidden_dim),
            NIRResBlock(hidden_dim, hidden_dim),
        )
        self.stage2 = nn.Sequential(
            NIRResBlock(hidden_dim, hidden_dim * 2, stride=2),
            NIRResBlock(hidden_dim * 2, hidden_dim * 2),
        )
        self.stage3 = nn.Sequential(
            NIRResBlock(hidden_dim * 2, hidden_dim * 4, stride=2),
            NIRResBlock(hidden_dim * 4, hidden_dim * 4),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, nir: torch.Tensor) -> torch.Tensor:
        x = _finite(nir, clamp=3.0)
        x = F.gelu(self.stem(x))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return _finite(self.proj(x), clamp=8.0)


# ═══════════════════════════════════════════════════════════════════════════════
# RGB-NIR Fusion
# ═══════════════════════════════════════════════════════════════════════════════

class RGBNIRFusion(nn.Module):
    """Gate-driven fusion of RGB (spatial/texture) and NIR (vegetation structure).

    fused = rgb_feat + α × σ(gate([rgb, nir])) × Δ(nir)
           with α ∈ [0, α_max]
    """

    def __init__(self, feature_dim: int = 768, dropout: float = 0.05,
                 alpha_init: float = 0.15, alpha_max: float = 0.30):
        super().__init__()
        self.alpha_max = float(alpha_max)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

        self.nir_residual = nn.Sequential(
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
                nn.init.zeros_(m.bias)

    def forward(self, rgb_feat: torch.Tensor, nir_feat: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.gate(torch.cat([rgb_feat, nir_feat], dim=-1)))
        alpha = self.alpha.clamp(0.0, self.alpha_max)
        scale = gate * alpha
        fused = rgb_feat + scale * self.nir_residual(nir_feat)
        return self.final_norm(fused), scale


# ═══════════════════════════════════════════════════════════════════════════════
# Main model
# ═══════════════════════════════════════════════════════════════════════════════

class ForestOpticalCLIPAdapter(nn.Module):
    """Optical encoder: RGB ViT-L main + NIR CNN auxiliary → gate fusion."""

    def __init__(
        self,
        checkpoint_path: str = "artifacts/pretrained/RemoteCLIP/RemoteCLIP-ViT-L-14.pt",
        ggt_checkpoint_path: str = "",
        clip_model_name: str = "artifacts/pretrained/CLIP/clip-vit-base-patch16",
        input_size: int = 224,
        feature_dim: int = 768,
        token_dim: int = 1024,
        clip_output_dim: int = 768,
        num_level0: int = 4,
        num_family: int = 25,
        num_genus: int = 30,
        num_species: int = 50,
        dropout: float = 0.05,
        use_nir: bool = True,
        use_spectral_aux: bool = True,    # compat: now controls NIR aux branch
        use_ndvi: bool = True,             # unused, kept for compat
        use_text_contrastive: bool = False,
        use_patch_pad: bool = True,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        target_tokens: int = 64,
        unfreeze_blocks: int = 0,
        use_center_token_dropout: bool = True,
        center_token_dropout: float = 0.10,
        spectral_alpha_init: float = 0.10,  # lowered from 0.15
        spectral_alpha_max: float = 0.60,    # raised from 0.30
        spectral_hidden_dim: int = 64,
        nir_dropout_prob: float = 0.1,      # Red-channel dropout to force NIR reliance
        use_encoder_geo: bool = False,       # inject 27-dim geo into ViT [CLS] token
        **_: object,
    ):
        super().__init__()
        self.input_size = input_size
        self.feature_dim = feature_dim
        self.token_dim = token_dim
        self.global_dim = feature_dim
        self.use_nir = use_nir
        self.use_spectral_aux = use_spectral_aux and use_nir
        self.use_text_contrastive = use_text_contrastive
        self.nir_dropout_prob = nir_dropout_prob if self.use_spectral_aux else 0.0
        self.unfreeze_blocks = max(0, unfreeze_blocks)
        self.use_center_token_dropout = use_center_token_dropout

        self.register_buffer("clip_mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("clip_std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False)

        self.patch_pad = (
            PatchAlignedPad(input_size=100, target_size=112, patch_size=14) if use_patch_pad else None
        )

        # ── RGB ViT-L/14 backbone (3ch, pure RemoteCLIP weights) ──
        self._load_vit_backbone(checkpoint_path, lora_r, lora_alpha, lora_dropout, unfreeze_blocks)

        self.center_token_dropout = (
            CenterAwareTokenDropout(
                grid_size=input_size // 14, max_drop_prob=center_token_dropout,
                center_drop_prob=0.0, has_cls_token=True,
            )
            if use_center_token_dropout else None
        )

        # ── NIR encoder (raw NIR → vegetation structure descriptor) ──
        self.nir_encoder = (
            NIREncoder(feature_dim=feature_dim, hidden_dim=spectral_hidden_dim)
            if self.use_spectral_aux else None
        )
        self.fusion = (
            RGBNIRFusion(feature_dim=feature_dim, dropout=dropout,
                         alpha_init=spectral_alpha_init, alpha_max=spectral_alpha_max)
            if self.use_spectral_aux else None
        )

        # ── Encoder-level geo injection (V3.2) ──
        self.use_encoder_geo = use_encoder_geo
        self.geo_mlp: Optional[EncoderGeoMLP] = (
            EncoderGeoMLP(out_dim=1024, hidden_dim=256, dropout=dropout, output_mode="bias")
            if use_encoder_geo else None
        )

        # ── Projections ──
        self.global_proj = nn.LayerNorm(clip_output_dim)  # 768 → 768 identity
        self.token_proj = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, feature_dim),
        )
        self.hierarchy_heads = HierarchyHeads(feature_dim, num_level0, num_family, num_genus, num_species)

        self.ggt_text_encoder = None
        self.text_proj = None
        self.nir_alpha = None
        self.local_rgb_alpha = None
        self.nir_token_gate = 0.0
        self.center_weight_mean = 0.0
        if use_text_contrastive and ggt_checkpoint_path:
            self._load_text_encoder(ggt_checkpoint_path, clip_model_name)

        self._init_projections()

        mode = "lora" if unfreeze_blocks <= 0 else f"ft_last{unfreeze_blocks}"
        geo_tag = " +encoder_geo" if use_encoder_geo else ""
        print(
            f"[Optical v7] RGB ViT-L/14 + LoRA (3ch pure pretrain) + "
            f"NIR encoder (raw, native res) + "
            f"gate fusion α∈[0,{spectral_alpha_max}] + {mode}{geo_tag}"
        )

    # ── ViT backbone (RGB 3ch — no conv1 expansion) ─────────────────────────

    def _visual_base(self):
        return self.visual.get_base_model() if hasattr(self.visual, "get_base_model") else self.visual

    def _load_vit_backbone(self, checkpoint_path, lora_r, lora_alpha, lora_dropout, unfreeze_blocks):
        base_model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained=None)
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        base_model.load_state_dict(ckpt, strict=False)
        visual = base_model.visual
        # conv1 stays 3ch — RemoteCLIP pretrained weights loaded as-is

        if unfreeze_blocks > 0:
            for p in visual.parameters():
                p.requires_grad_(False)
            total_blocks = len(visual.transformer.resblocks)
            for idx in range(total_blocks - unfreeze_blocks, total_blocks):
                for p in visual.transformer.resblocks[idx].parameters():
                    p.requires_grad_(True)
            for p in visual.ln_post.parameters():
                p.requires_grad_(True)
            self.visual = visual
        else:
            lora_config = LoraConfig(
                r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                target_modules=["out_proj", "c_fc", "c_proj"], bias="none",
            )
            self.visual = get_peft_model(visual, lora_config)
        del base_model

    def _load_text_encoder(self, ggt_path: str, clip_model: str):
        from third_party.geotreeclip.model_loading import load_geotreeclip_checkpoint
        ggt, _ = load_geotreeclip_checkpoint(
            checkpoint_path=ggt_path, device="cpu", in_channels=12,
            temperature=0.07, clip_model_name=clip_model, local_files_only=True,
        )
        self.ggt_text_encoder = ggt.text_encoder
        for p in self.ggt_text_encoder.parameters():
            p.requires_grad_(False)
        self.text_proj = nn.Linear(512, self.feature_dim) if self.feature_dim != 512 else nn.Identity()
        del ggt

    def _init_projections(self):
        for module in (self.global_proj, self.token_proj):
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    # ── Input preparation ────────────────────────────────────────────────────

    def _prepare_rgb(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """RGB 3ch → CLIP normalization → ViT input."""
        images = torch.nan_to_num(images, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        rgb_raw = images[:, :3]  # [B, 3, H, W]
        if self.patch_pad is not None and rgb_raw.shape[-1] == 100:
            rgb_raw = self.patch_pad(rgb_raw)
        rgb = F.interpolate(rgb_raw, size=(self.input_size, self.input_size),
                            mode="bicubic", align_corners=False, antialias=True)
        rgb = _finite((rgb - self.clip_mean) / self.clip_std, clamp=8.0)
        return rgb_raw, rgb

    def _prepare_nir(self, images: torch.Tensor) -> Optional[torch.Tensor]:
        """Extract NIR channel → native-resolution NIR features."""
        if not self.use_spectral_aux or images.shape[1] < 4:
            return None
        nir = images[:, 3:4]  # [B, 1, H, W]
        nir = torch.nan_to_num(nir, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        # Keep at native resolution — no resize. NIR spatial detail matters.
        # Per-image z-score normalize for robustness to varying illumination.
        nir_mean = nir.mean(dim=(-2, -1), keepdim=True)
        nir_std = nir.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        nir = torch.clamp((nir - nir_mean) / nir_std, -3.0, 3.0)
        return self.nir_encoder(nir)

    # ── Forward ──────────────────────────────────────────────────────────────

    def _forward_visual_with_tokens(self, x: torch.Tensor, geo: Optional[torch.Tensor] = None, geo_mask: Optional[torch.Tensor] = None):
        visual = self._visual_base()
        z = visual._embeds(x)
        # V3.2: inject geo into [CLS] token before transformer so geo signal
        # participates in self-attention across all blocks.
        if geo is not None and self.geo_mlp is not None:
            (geo_bias,) = self.geo_mlp(geo, geo_mask)  # (B, 1024)
            z[:, 0] = z[:, 0] + geo_bias
        center_prior_drop = 0.0
        if self.center_token_dropout is not None:
            z, dropped = self.center_token_dropout(z)
            center_prior_drop = dropped.detach().item()
        z = visual.transformer(z)
        pooled, tokens = visual._pool(z)
        if visual.proj is not None:
            pooled = pooled @ visual.proj
        return _finite(pooled, clamp=8.0), _finite(tokens, clamp=8.0), center_prior_drop

    def forward(self, images, text_data=None, aux_data=None, img_mask=None, aux_mask=None, geo=None, geo_mask=None):
        device = images.device

        # RGB spatial branch (with optional Red-channel dropout for NIR robustness)
        _rgb_raw, rgb = self._prepare_rgb(images)
        if self.training and self.nir_dropout_prob > 0:
            mask = torch.rand(rgb.size(0), device=device) < self.nir_dropout_prob
            if mask.any():
                rgb[mask, 0] = rgb[mask, 0].mean(dim=(-2, -1), keepdim=True)  # replace Red with channel mean
        pooled_clip, patch_tokens, center_prior_drop = self._forward_visual_with_tokens(rgb, geo=geo, geo_mask=geo_mask)
        global_feat = _finite(self.global_proj(pooled_clip), clamp=8.0)
        tokens = _finite(self.token_proj(patch_tokens), clamp=8.0)

        # NIR spectral branch (complementary — different channels)
        gate_mean = 0.0
        if self.use_spectral_aux and self.nir_encoder is not None:
            nir_feat = self._prepare_nir(images)
            global_feat, gate = self.fusion(global_feat, nir_feat)
            gate_mean = gate.mean().detach().item()

        logits = self.hierarchy_heads(global_feat)
        return {
            "global_feature": global_feat,
            "tokens": tokens,
            "attention_mask": torch.ones(images.size(0), tokens.size(1), device=device),
            "modality": "optical",
            "aux_feature": torch.zeros(images.size(0), self.feature_dim, device=device),
            "logits": logits,
            "nir_gate_mean": gate_mean,
            "center_prior_drop": center_prior_drop,
        }

    def forward_contrastive(self, images, text_data, aux_data=None, img_mask=None, aux_mask=None):
        out = self.forward(images, text_data, aux_data, img_mask, aux_mask)
        if self.ggt_text_encoder is not None:
            with torch.no_grad():
                text_features = self.ggt_text_encoder(text_data)
            out["text_features"] = self.text_proj(text_features) if self.text_proj is not None else text_features
        else:
            out["text_features"] = torch.zeros(
                out["global_feature"].size(0), self.feature_dim,
                device=out["global_feature"].device,
            )
        return out

    # ── Parameter helpers ────────────────────────────────────────────────────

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
        parts = {
            "vit_lora": self._count_module_params(self.visual),
            "nir_encoder": self._count_module_params(self.nir_encoder),
            "fusion": self._count_module_params(self.fusion),
            "center_token_dropout": self._count_module_params(self.center_token_dropout),
            "global_proj": self._count_module_params(self.global_proj),
            "token_proj": self._count_module_params(self.token_proj),
            "hierarchy_heads": self._count_module_params(self.hierarchy_heads),
        }
        parts["total"] = {
            "total": sum(v["total"] for k, v in parts.items() if k != "total"),
            "trainable": sum(v["trainable"] for k, v in parts.items() if k != "total"),
        }
        parts["total"]["trainable_ratio"] = round(
            parts["total"]["trainable"] / max(parts["total"]["total"], 1) * 100.0, 4
        )
        return parts

    def parameter_groups(self, base_lr: float, head_lr: float = None, backbone_lr: float = None):
        head_lr = head_lr or base_lr
        backbone_lr = backbone_lr or base_lr * 0.2
        nir_lr = base_lr * 1.8  # NIR encoder trained from scratch
        groups = [
            {"params": [], "lr": backbone_lr, "name": "vit_lora"},
            {"params": [], "lr": nir_lr, "name": "nir_encoder"},
            {"params": [], "lr": base_lr, "name": "fusion_and_proj"},
            {"params": [], "lr": head_lr, "name": "heads"},
        ]
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("hierarchy_heads."):
                groups[3]["params"].append(param)
            elif name.startswith("visual."):
                groups[0]["params"].append(param)
            elif name.startswith("nir_encoder."):
                groups[1]["params"].append(param)
            else:
                groups[2]["params"].append(param)
        return [g for g in groups if g["params"]]
