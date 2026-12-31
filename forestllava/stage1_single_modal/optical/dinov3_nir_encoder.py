"""DINOv3 ViT-L/16 RGB backbone + ForestCLIP NIR branch.

This optical encoder keeps the V7 RGB/NIR split design but replaces the
RemoteCLIP visual tower with a visual-only DINOv3 ViT.  It is intended for the
case where the image backbone should be re-aligned to the project GGT text
tower instead of inheriting a different CLIP text space.

Inputs:
  images: [B, 4, H, W], channels = RGB + NIR

Outputs:
  global_feature: [B, D]
  tokens: [B, N, D]
  mid_tokens: [B, N, D] when return_multilevel_tokens=True
"""

from __future__ import annotations

from pathlib import Path
import math
from typing import Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from forestllava.common.model.center_prior import CenterAwareTokenPooling
from forestllava.common.model.encoder_geo_mlp import EncoderGeoMLP
from forestllava.common.model.hierarchy_heads import HierarchyHeads
from forestllava.stage1_single_modal.optical.clip_adapter import (
    IMAGENET_MEAN_RGB,
    IMAGENET_STD_RGB,
    NIREncoder,
    RGBNIRFusion,
    _finite,
)


DEFAULT_DINOV3_ROOT = "artifacts/pretrained/DINOv3"
DEFAULT_DINOV3_VITL16_SAT_DIR = f"{DEFAULT_DINOV3_ROOT}/timm-vit_large_patch16_dinov3.sat493m"
DEFAULT_DINOV3_VITL16_LVD_DIR = f"{DEFAULT_DINOV3_ROOT}/timm-vit_large_patch16_dinov3.lvd1689m"
DEFAULT_DINOV3_FACEBOOK_LVD_DIR = f"{DEFAULT_DINOV3_ROOT}/dinov3-vitl16-pretrain-lvd1689m"

# Backward-compatible import name used by the training entrypoints.  The SAT
# checkpoint is the preferred optical default because it is still visual-only
# DINOv3 pretraining, but the pretraining domain is closer to remote sensing.
DEFAULT_DINOV3_VITL16_DIR = DEFAULT_DINOV3_VITL16_SAT_DIR
DEFAULT_DINOV3_VITL16_PTH = f"{DEFAULT_DINOV3_VITL16_DIR}/model.safetensors"

DINOV3_MODEL_NAMES = {
    "vit_large_patch16_dinov3": 1024,
    "vit_large_patch16_dinov3.lvd1689m": 1024,
    "vit_large_patch16_dinov3.sat493m": 1024,
    "vit_large_patch16_dinov3_qkvb.lvd1689m": 1024,
    "vit_large_patch16_dinov3_qkvb.sat493m": 1024,
    "vit_base_patch16_dinov3": 768,
    "vit_base_patch16_dinov3.lvd1689m": 768,
    "vit_base_patch16_dinov3_qkvb.lvd1689m": 768,
}


def _alpha_logit(alpha_init: float, alpha_max: float) -> float:
    ratio = min(max(float(alpha_init) / max(float(alpha_max), 1e-6), 1e-4), 1.0 - 1e-4)
    return math.log(ratio / (1.0 - ratio))


class SpectralResidualFusion(nn.Module):
    """Fuse a bounded NIR residual into the RGB feature from a pretrained visual backbone.
    
    Args:
        rgb_feat: Projected RGB feature with shape [B, D].
        spectral_feat: NIR or spectral-index feature with shape [B, D].
    
    Returns:
        Fused feature and residual scale."""

    def __init__(
        self,
        feature_dim: int = 768,
        dropout: float = 0.05,
        alpha_init: float = 0.03,
        alpha_max: float = 0.15,
    ):
        super().__init__()
        self.alpha_max = float(alpha_max)
        self.alpha_logit = nn.Parameter(torch.tensor(_alpha_logit(alpha_init, alpha_max), dtype=torch.float32))
        self.residual = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, max(64, feature_dim // 4)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(64, feature_dim // 4), 1),
        )
        self.final_norm = nn.LayerNorm(feature_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, rgb_feat: torch.Tensor, spectral_feat: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        gate = torch.sigmoid(self.gate(torch.cat([rgb_feat, spectral_feat], dim=-1)))
        alpha = self.alpha_max * torch.sigmoid(self.alpha_logit)
        delta = self.residual(spectral_feat)
        scale = gate * alpha
        fused = self.final_norm(rgb_feat + scale * delta)
        diag = {
            "gate": scale,
            "alpha": alpha.detach(),
            "delta_norm": delta.detach().norm(dim=-1).mean(),
            "anchor_cos": F.cosine_similarity(fused.detach(), rgb_feat.detach(), dim=-1).mean(),
        }
        return _finite(fused, clamp=8.0), diag


def _first_existing_weight(path_or_dir: str) -> str:
    """Resolve a local DINOv3 weight file from a path or HuggingFace snapshot dir."""
    p = Path(path_or_dir)
    if p.is_file():
        return str(p)
    if not p.exists():
        return ""
    candidates = [
        "pytorch_model.bin",
        "model.safetensors",
        "dinov3_vitl16_pretrain_lvd1689m.pth",
        "dinov3_vitl16_pretrain_sat493m.pth",
        "dinov3_vitb16_pretrain_lvd1689m.pth",
    ]
    for name in candidates:
        c = p / name
        if c.exists():
            return str(c)
    for pattern in ("*.pth", "*.pt", "*.bin", "*.safetensors"):
        found = sorted(p.glob(pattern))
        if found:
            return str(found[0])
    return ""


def _load_state_dict(weight_path: str) -> Dict[str, torch.Tensor]:
    if not weight_path:
        return {}
    path = Path(weight_path)
    if not path.exists():
        return {}
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(str(path), map_location="cpu")
    if isinstance(state, dict):
        for key in ("state_dict", "model", "teacher", "student", "module"):
            maybe = state.get(key)
            if isinstance(maybe, dict):
                state = maybe
                break
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint type for {weight_path}: {type(state)}")
    clean = {}
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        nk = key
        for prefix in ("module.", "backbone.", "visual.", "model."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        clean[nk] = value
    return clean


def _pretrained_cfg_name(model_name: str, checkpoint_path: str) -> str:
    """Choose the timm pretrained config whose normalization should be used."""
    if "." in model_name:
        return model_name
    lowered = str(checkpoint_path).lower()
    if "sat493m" in lowered and model_name.startswith("vit_large_patch16_dinov3"):
        return "vit_large_patch16_dinov3.sat493m"
    if "lvd1689m" in lowered and model_name.startswith("vit_large_patch16_dinov3"):
        return "vit_large_patch16_dinov3.lvd1689m"
    if "lvd1689m" in lowered and model_name.startswith("vit_base_patch16_dinov3"):
        return "vit_base_patch16_dinov3.lvd1689m"
    return model_name


def _normalization_for(model_name: str, checkpoint_path: str) -> tuple[tuple[float, float, float], tuple[float, float, float], str]:
    """Read timm's DINOv3 normalization; fall back to ImageNet if untagged."""
    cfg_name = _pretrained_cfg_name(model_name, checkpoint_path)
    try:
        cfg = timm.models.get_pretrained_cfg(cfg_name)
    except Exception:
        cfg = None
    if cfg is None:
        return tuple(IMAGENET_MEAN_RGB), tuple(IMAGENET_STD_RGB), cfg_name
    return tuple(cfg.mean), tuple(cfg.std), cfg_name


class ForestOpticalDINOv3NIR(nn.Module):
    """Visual-only DINOv3 RGB branch + native NIR CNN branch for optical V7/SemCLIP."""

    def __init__(
        self,
        model_name: str = "vit_large_patch16_dinov3.sat493m",
        checkpoint_path: str = DEFAULT_DINOV3_VITL16_DIR,
        input_size: int = 224,
        feature_dim: int = 768,
        num_level0: int = 4,
        num_family: int = 25,
        num_genus: int = 30,
        num_species: int = 50,
        dropout: float = 0.05,
        train_mode: str = "lora",
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        unfreeze_blocks: int = 0,
        use_nir: bool = True,
        use_spectral_aux: Optional[bool] = None,
        spectral_alpha_init: float = 0.10,
        spectral_alpha_max: float = 0.60,
        spectral_hidden_dim: int = 64,
        nir_dropout_prob: float = 0.10,
        nir_fusion_mode: str = "legacy_gate",
        use_nir_indices: bool = False,
        use_center_pool: bool = False,
        center_pool_strength: float = 0.20,
        center_pool_residual_scale: float = 0.05,
        use_encoder_geo: bool = False,
        return_multilevel_tokens: bool = False,
        mid_token_block: Optional[int] = None,
        load_pretrained: bool = True,
        require_pretrained: bool = True,
        **_: object,
    ):
        super().__init__()
        if model_name not in DINOV3_MODEL_NAMES:
            raise ValueError(f"Unsupported DINOv3 model_name={model_name}. Expected {sorted(DINOV3_MODEL_NAMES)}")
        if train_mode not in {"frozen", "lora", "last_blocks", "full"}:
            raise ValueError(f"Unsupported DINOv3 train_mode={train_mode}")
        if nir_fusion_mode not in {"legacy_gate", "spectral_residual"}:
            raise ValueError(f"Unsupported nir_fusion_mode={nir_fusion_mode}")

        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        self.input_size = int(input_size)
        self.feature_dim = int(feature_dim)
        self.backbone_dim = DINOV3_MODEL_NAMES[model_name]
        self.global_dim = int(feature_dim)
        self.train_mode = train_mode
        self.use_nir = bool(use_nir)
        self.use_spectral_aux = bool(use_nir if use_spectral_aux is None else (use_nir and use_spectral_aux))
        self.nir_fusion_mode = nir_fusion_mode
        self.use_nir_indices = bool(use_nir_indices and nir_fusion_mode == "spectral_residual")
        self.nir_dropout_prob = float(nir_dropout_prob) if self.use_spectral_aux else 0.0
        self.use_center_pool = bool(use_center_pool)
        self.use_encoder_geo = bool(use_encoder_geo)
        self.return_multilevel_tokens = bool(return_multilevel_tokens)
        self.mid_token_block = mid_token_block

        rgb_mean, rgb_std, cfg_name = _normalization_for(model_name, checkpoint_path)
        self.pretrained_cfg_name = cfg_name
        self.register_buffer("rgb_mean", torch.tensor(rgb_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor(rgb_std).view(1, 3, 1, 1), persistent=False)

        self.rgb_backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        if load_pretrained:
            self.load_report = self._load_pretrained(checkpoint_path, require_pretrained=require_pretrained)
        else:
            self.load_report = {
                "checkpoint_path": checkpoint_path,
                "resolved_weight": None,
                "loaded": 0,
                "skipped": 0,
                "reason": "pretrained_loading_disabled",
            }
        self.configure_trainable(train_mode, lora_r, lora_alpha, lora_dropout, unfreeze_blocks)

        self.global_proj = nn.Sequential(
            nn.LayerNorm(self.backbone_dim),
            nn.Linear(self.backbone_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
        )
        self.token_proj = nn.Sequential(
            nn.LayerNorm(self.backbone_dim),
            nn.Linear(self.backbone_dim, feature_dim),
            nn.LayerNorm(feature_dim),
        )
        self.center_pool = (
            CenterAwareTokenPooling(
                token_dim=self.backbone_dim,
                out_dim=feature_dim,
                grid_size=input_size // 16,
                strength_init=center_pool_strength,
            )
            if self.use_center_pool
            else None
        )
        if self.center_pool is not None:
            self.center_scale = nn.Parameter(torch.tensor(float(center_pool_residual_scale)))
            self.center_norm = nn.LayerNorm(feature_dim)
        else:
            self.register_buffer("center_scale", torch.tensor(0.0), persistent=False)
            self.center_norm = nn.Identity()
        nir_in_channels = 4 if self.use_nir_indices else 1
        self.nir_encoder = (
            NIREncoder(feature_dim=feature_dim, hidden_dim=spectral_hidden_dim, in_channels=nir_in_channels)
            if self.use_spectral_aux else None
        )
        if self.use_spectral_aux and self.nir_fusion_mode == "spectral_residual":
            self.fusion = SpectralResidualFusion(
                feature_dim=feature_dim,
                dropout=dropout,
                alpha_init=spectral_alpha_init,
                alpha_max=spectral_alpha_max,
            )
        elif self.use_spectral_aux:
            self.fusion = RGBNIRFusion(
                feature_dim=feature_dim,
                dropout=dropout,
                alpha_init=spectral_alpha_init,
                alpha_max=spectral_alpha_max,
            )
        else:
            self.fusion = None
        self.geo_mlp: Optional[EncoderGeoMLP] = (
            EncoderGeoMLP(out_dim=feature_dim, hidden_dim=256, dropout=dropout, output_mode="bias")
            if self.use_encoder_geo else None
        )
        self.hierarchy_heads = HierarchyHeads(feature_dim, num_level0, num_family, num_genus, num_species)
        self._init_new_layers()

        geo_tag = " +encoder_geo" if self.use_encoder_geo else ""
        center_tag = " +center_pool" if self.use_center_pool else ""
        if self.use_spectral_aux:
            print(
                f"[Optical DINOv3-NIR] {model_name} ({train_mode}) + "
                f"NIR CNN native branch + {nir_fusion_mode} alpha<= {spectral_alpha_max} "
                f"indices={self.use_nir_indices}{center_tag}{geo_tag}"
            )
        else:
            print(
                f"[Optical DINOv3-NIR] {model_name} ({train_mode}) RGB-only{center_tag}{geo_tag}"
            )
        print(f"[Optical DINOv3-NIR] normalization_cfg={self.pretrained_cfg_name} mean={rgb_mean} std={rgb_std}")
        print(f"[Optical DINOv3-NIR] load_report={self.load_report}")

    def _rgb_blocks(self):
        """Return the underlying ViT block list, including PEFT-wrapped backbones."""
        candidates = [self.rgb_backbone]
        base_model = getattr(self.rgb_backbone, "base_model", None)
        if base_model is not None:
            candidates.append(base_model)
            inner = getattr(base_model, "model", None)
            if inner is not None:
                candidates.append(inner)
        inner = getattr(self.rgb_backbone, "model", None)
        if inner is not None:
            candidates.append(inner)
        for candidate in candidates:
            blocks = getattr(candidate, "blocks", None)
            if blocks is not None:
                return blocks
        return None

    def _mid_block_index(self) -> Optional[int]:
        blocks = self._rgb_blocks()
        if not self.return_multilevel_tokens or blocks is None:
            return None
        try:
            n_blocks = len(blocks)
        except TypeError:
            return None
        if n_blocks <= 0:
            return None
        if self.mid_token_block is None:
            return max(0, int(round(n_blocks * 0.58)) - 1)
        return max(0, min(int(self.mid_token_block), n_blocks - 1))

    @staticmethod
    def _patch_tokens_from_sequence(tokens: torch.Tensor, patch_len: Optional[int] = None) -> torch.Tensor:
        """Convert a ViT token sequence to patch tokens, preserving native order."""
        if tokens.dim() != 3:
            raise RuntimeError(f"Expected ViT sequence [B,N,D], got {tuple(tokens.shape)}")
        if patch_len is None:
            return tokens[:, 1:] if tokens.size(1) > 1 else tokens
        if tokens.size(1) == patch_len:
            return tokens
        if tokens.size(1) == patch_len + 1:
            return tokens[:, 1:]
        if tokens.size(1) > patch_len:
            return tokens[:, -patch_len:]
        return tokens

    def _load_pretrained(self, checkpoint_path: str, require_pretrained: bool) -> Dict[str, object]:
        weight_path = _first_existing_weight(checkpoint_path)
        report: Dict[str, object] = {
            "checkpoint_path": checkpoint_path,
            "resolved_weight": weight_path,
            "loaded": 0,
            "skipped": 0,
        }
        if not weight_path:
            report["reason"] = "weight_not_found"
            if require_pretrained:
                raise FileNotFoundError(
                    "DINOv3 local pretrained weight was not found. "
                    f"Expected a file or snapshot under: {checkpoint_path}. "
                    "Download timm/vit_large_patch16_dinov3.sat493m or an authorized "
                    "facebook DINOv3 snapshot, then pass --dinov3_checkpoint to the local file/dir."
                )
            return report
        state = _load_state_dict(weight_path)
        own = self.rgb_backbone.state_dict()
        loadable = {
            k: v for k, v in state.items()
            if k in own and tuple(v.shape) == tuple(own[k].shape)
        }
        msg = self.rgb_backbone.load_state_dict(loadable, strict=False)
        report.update({
            "loaded": len(loadable),
            "skipped": len([k for k in state if k not in loadable]),
            "missing": len(msg.missing_keys),
            "unexpected": len(msg.unexpected_keys),
        })
        return report

    def configure_trainable(
        self,
        train_mode: str,
        lora_r: int,
        lora_alpha: float,
        lora_dropout: float,
        unfreeze_blocks: int,
    ) -> None:
        for p in self.rgb_backbone.parameters():
            p.requires_grad_(False)
        if train_mode == "frozen":
            return
        if train_mode == "full":
            for p in self.rgb_backbone.parameters():
                p.requires_grad_(True)
            return
        if train_mode == "last_blocks" or unfreeze_blocks > 0:
            blocks = getattr(self.rgb_backbone, "blocks", None)
            if blocks is not None:
                for block in blocks[-max(1, int(unfreeze_blocks)):]:
                    for p in block.parameters():
                        p.requires_grad_(True)
            for attr in ("norm", "fc_norm"):
                module = getattr(self.rgb_backbone, attr, None)
                if module is not None:
                    for p in module.parameters():
                        p.requires_grad_(True)
            return
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["qkv", "proj", "fc1", "fc2"],
            bias="none",
        )
        self.rgb_backbone = get_peft_model(self.rgb_backbone, lora_config)

    @property
    def nir_alpha(self) -> Optional[torch.Tensor]:
        if self.fusion is None:
            return None
        if isinstance(self.fusion, SpectralResidualFusion):
            return self.fusion.alpha_max * torch.sigmoid(self.fusion.alpha_logit)
        alpha = getattr(self.fusion, "alpha", None)
        if isinstance(alpha, torch.Tensor):
            return alpha.clamp(0.0, getattr(self.fusion, "alpha_max", 1.0))
        return None

    def _init_new_layers(self) -> None:
        for module in (self.global_proj, self.token_proj):
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def _prepare_rgb(self, images: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(images[:, :3], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        x = F.interpolate(
            x,
            size=(self.input_size, self.input_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        return _finite((x - self.rgb_mean) / self.rgb_std, clamp=8.0)

    @staticmethod
    def _standardize_per_channel(x: torch.Tensor, clamp: float = 3.0) -> torch.Tensor:
        mean = x.mean(dim=(-2, -1), keepdim=True)
        std = x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return torch.clamp((x - mean) / std, -clamp, clamp)

    def _prepare_nir(self, images: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.use_spectral_aux or self.nir_encoder is None or images.size(1) < 4:
            return None
        clean = torch.nan_to_num(images[:, :4], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        nir = clean[:, 3:4]
        if self.use_nir_indices:
            red = clean[:, 0:1]
            eps = 1e-4
            ndvi_like = (nir - red) / (nir + red + eps)
            nir_minus_red = nir - red
            nir_ratio = torch.clamp(nir / (red + eps), 0.0, 3.0) / 3.0
            cues = torch.cat([nir, nir_minus_red, ndvi_like, nir_ratio], dim=1)
            cues = self._standardize_per_channel(cues, clamp=3.0)
        else:
            cues = self._standardize_per_channel(nir, clamp=3.0)
        if self.training and self.nir_dropout_prob > 0:
            drop = torch.rand(cues.size(0), 1, 1, 1, device=cues.device) < self.nir_dropout_prob
            cues = torch.where(drop, torch.zeros_like(cues), cues)
        return self.nir_encoder(cues)

    def _forward_rgb(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        mid_cache: Dict[str, torch.Tensor] = {}
        handle = None
        mid_idx = self._mid_block_index()
        blocks = self._rgb_blocks()
        if mid_idx is not None and blocks is not None:
            def _capture_mid_tokens(_module, _inputs, output):
                value = output[0] if isinstance(output, (tuple, list)) and output else output
                if isinstance(value, torch.Tensor) and value.dim() == 3:
                    mid_cache["tokens"] = value

            handle = blocks[mid_idx].register_forward_hook(_capture_mid_tokens)
        try:
            features = self.rgb_backbone.forward_features(rgb)
        finally:
            if handle is not None:
                handle.remove()
        if isinstance(features, dict):
            patch_tokens = features.get("x_norm_patchtokens")
            tokens = patch_tokens if isinstance(patch_tokens, torch.Tensor) else None
            if tokens is None:
                tokens = features.get("x_norm")
            if tokens is None:
                tokens = features.get("last_hidden_state")
            cls = features.get("x_norm_clstoken")
            if cls is None and tokens is not None and tokens.dim() == 3 and tokens.size(1) > 1:
                cls = tokens[:, 0]
            if isinstance(patch_tokens, torch.Tensor):
                patch_tokens = patch_tokens
            elif isinstance(tokens, torch.Tensor):
                patch_tokens = self._patch_tokens_from_sequence(tokens)
            else:
                patch_tokens = None
        else:
            tokens = features
            cls = None
            patch_tokens = self._patch_tokens_from_sequence(tokens) if isinstance(tokens, torch.Tensor) else None
        if not isinstance(tokens, torch.Tensor) or tokens.dim() != 3 or not isinstance(patch_tokens, torch.Tensor):
            raise RuntimeError(f"Unexpected DINOv3 forward_features output: {type(features)}")
        if cls is None:
            cls = self.rgb_backbone.forward_head(tokens, pre_logits=True)
        mid_tokens = mid_cache.get("tokens")
        if isinstance(mid_tokens, torch.Tensor):
            mid_tokens = self._patch_tokens_from_sequence(mid_tokens, patch_len=patch_tokens.size(1))
        return _finite(cls, clamp=8.0), _finite(patch_tokens, clamp=8.0), (
            _finite(mid_tokens, clamp=8.0) if isinstance(mid_tokens, torch.Tensor) else None
        )

    def forward(
        self,
        images: torch.Tensor,
        text_data=None,
        aux_data=None,
        img_mask=None,
        aux_mask=None,
        geo: Optional[torch.Tensor] = None,
        geo_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        rgb = self._prepare_rgb(images)
        if self.training and self.nir_dropout_prob > 0 and self.nir_fusion_mode == "legacy_gate":
            mask = torch.rand(rgb.size(0), device=rgb.device) < self.nir_dropout_prob
            if mask.any():
                rgb[mask, 0] = rgb[mask, 0].mean(dim=(-2, -1), keepdim=True)

        global_raw, tokens_raw, mid_tokens_raw = self._forward_rgb(rgb)
        global_feat = _finite(self.global_proj(global_raw), clamp=8.0)
        center_pool_mean = 0.0
        center_pool_scale = 0.0
        if self.center_pool is not None:
            center_feat, center_weights = self.center_pool(tokens_raw)
            scale = self.center_scale.clamp(0.0, 0.20)
            global_feat = self.center_norm(global_feat + scale * center_feat)
            center_pool_mean = float(center_weights.mean().detach().cpu())
            center_pool_scale = float(scale.detach().cpu())
        if geo is not None and self.geo_mlp is not None:
            (geo_bias,) = self.geo_mlp(geo, geo_mask)
            global_feat = global_feat + geo_bias
        rgb_anchor_feat = global_feat
        tokens = _finite(self.token_proj(tokens_raw), clamp=8.0)
        mid_tokens = (
            _finite(self.token_proj(mid_tokens_raw), clamp=8.0)
            if isinstance(mid_tokens_raw, torch.Tensor)
            else None
        )

        gate_mean = 0.0
        alpha_value = 0.0
        residual_norm = 0.0
        anchor_cos = 1.0
        if self.use_spectral_aux and self.nir_encoder is not None and self.fusion is not None:
            nir_feat = self._prepare_nir(images)
            if nir_feat is not None:
                fused, diag = self.fusion(global_feat, nir_feat)
                global_feat = fused
                if isinstance(diag, dict):
                    gate_mean = diag["gate"].mean().detach().item()
                    alpha_value = float(diag["alpha"].detach().cpu()) if "alpha" in diag else 0.0
                    residual_norm = float(diag["delta_norm"].detach().cpu()) if "delta_norm" in diag else 0.0
                    anchor_cos = float(diag["anchor_cos"].detach().cpu()) if "anchor_cos" in diag else 1.0
                else:
                    gate_mean = diag.mean().detach().item()

        logits = self.hierarchy_heads(global_feat)
        rgb_anchor_loss = (1.0 - F.cosine_similarity(global_feat, rgb_anchor_feat.detach(), dim=-1)).mean()
        out = {
            "global_feature": global_feat,
            "tokens": tokens,
            "attention_mask": torch.ones(images.size(0), tokens.size(1), device=images.device),
            "modality": "optical",
            "aux_feature": torch.zeros(images.size(0), self.feature_dim, device=images.device),
            "logits": logits,
            "nir_gate_mean": gate_mean,
            "nir_alpha": alpha_value,
            "nir_residual_norm": residual_norm,
            "rgb_anchor_cos": anchor_cos,
            "rgb_anchor_loss": rgb_anchor_loss,
            "center_pool_mean": center_pool_mean,
            "center_pool_scale": center_pool_scale,
            "nir_fusion_mode": self.nir_fusion_mode,
            "use_nir_indices": self.use_nir_indices,
            "dinov3_model_name": self.model_name,
            "dinov3_pretrained_cfg": self.pretrained_cfg_name,
        }
        if mid_tokens is not None:
            out["mid_tokens"] = mid_tokens
        if isinstance(mid_tokens_raw, torch.Tensor):
            out["mid_tokens_native"] = mid_tokens_raw
        return out

    def forward_contrastive(self, images, text_data=None, aux_data=None, img_mask=None, aux_mask=None):
        out = self.forward(images, text_data, aux_data, img_mask, aux_mask)
        out["text_features"] = torch.zeros(
            out["global_feature"].size(0),
            self.feature_dim,
            device=out["global_feature"].device,
            dtype=out["global_feature"].dtype,
        )
        return out

    def trainable_param_info(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        ratio = trainable / max(total, 1) * 100.0
        return f"{trainable:,} / {total:,} ({ratio:.1f}%)"

    @staticmethod
    def _count_module_params(module: Optional[nn.Module]) -> Dict[str, float]:
        if module is None:
            return {"total": 0, "trainable": 0, "trainable_ratio": 0.0}
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "trainable_ratio": round(trainable / total * 100.0, 4) if total else 0.0,
        }

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        parts = {
            "rgb_dinov3": self._count_module_params(self.rgb_backbone),
            "nir_encoder": self._count_module_params(self.nir_encoder),
            "fusion": self._count_module_params(self.fusion),
            "center_pool": self._count_module_params(self.center_pool),
            "global_proj": self._count_module_params(self.global_proj),
            "token_proj": self._count_module_params(self.token_proj),
            "geo_mlp": self._count_module_params(self.geo_mlp),
            "hierarchy_heads": self._count_module_params(self.hierarchy_heads),
        }
        parts["total"] = {
            "total": sum(v["total"] for k, v in parts.items() if k != "total"),
            "trainable": sum(v["trainable"] for k, v in parts.items() if k != "total"),
        }
        parts["total"]["trainable_ratio"] = round(
            parts["total"]["trainable"] / max(parts["total"]["total"], 1) * 100.0,
            4,
        )
        return parts

    def parameter_groups(self, base_lr: float, head_lr: Optional[float] = None, backbone_lr: Optional[float] = None):
        head_lr = head_lr or base_lr
        backbone_lr = backbone_lr or base_lr * 0.2
        nir_lr = base_lr * 1.8
        groups = [
            {"params": [], "lr": backbone_lr, "name": "dinov3_lora_or_tail"},
            {"params": [], "lr": nir_lr, "name": "nir_encoder"},
            {"params": [], "lr": base_lr, "name": "fusion_and_proj"},
            {"params": [], "lr": head_lr, "name": "heads"},
        ]
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("hierarchy_heads."):
                groups[3]["params"].append(param)
            elif name.startswith("rgb_backbone."):
                groups[0]["params"].append(param)
            elif name.startswith("nir_encoder."):
                groups[1]["params"].append(param)
            else:
                groups[2]["params"].append(param)
        return [g for g in groups if g["params"]]
