"""Optical ConvNeXt encoder with an auxiliary near-infrared branch.

The RGB branch produces global and local features. The native-resolution NIR branch contributes a gated residual."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_small, convnext_tiny

from forestllava.common.model.encoder_geo_mlp import EncoderGeoMLP
from forestllava.common.model.hierarchy_heads import HierarchyHeads
from forestllava.stage1_single_modal.optical.clip_adapter import (
    IMAGENET_MEAN_RGB,
    IMAGENET_STD_RGB,
    NIREncoder,
    RGBNIRFusion,
    _finite,
)


DEFAULT_CONVNEXT_TINY_CKPT = "artifacts/pretrained/torchvision/convnext_tiny-983f1562.pth"
CONVNEXT_DIMS = {
    "convnext_tiny": 768,
    "convnext_small": 768,
}


class ForestOpticalConvNeXtNIR(nn.Module):
    """ConvNeXt RGB branch + native NIR CNN branch for SemCLIP optical ablation."""

    def __init__(
        self,
        variant: str = "convnext_tiny",
        checkpoint_path: str = DEFAULT_CONVNEXT_TINY_CKPT,
        input_size: int = 224,
        feature_dim: int = 768,
        num_level0: int = 4,
        num_family: int = 25,
        num_genus: int = 30,
        num_species: int = 50,
        dropout: float = 0.05,
        train_mode: str = "last2_stages",
        use_nir: bool = True,
        use_spectral_aux: Optional[bool] = None,
        spectral_alpha_init: float = 0.12,
        spectral_alpha_max: float = 0.55,
        spectral_hidden_dim: int = 64,
        nir_dropout_prob: float = 0.10,
        use_encoder_geo: bool = False,
        **_: object,
    ):
        super().__init__()
        if variant not in CONVNEXT_DIMS:
            raise ValueError(f"Unsupported ConvNeXt variant={variant}. Expected one of {sorted(CONVNEXT_DIMS)}")
        if train_mode not in {"frozen", "last_stage", "last2_stages", "full"}:
            raise ValueError(f"Unsupported ConvNeXt train_mode={train_mode}")

        self.variant = variant
        self.checkpoint_path = checkpoint_path
        self.input_size = int(input_size)
        self.feature_dim = int(feature_dim)
        self.global_dim = int(feature_dim)
        self.backbone_dim = CONVNEXT_DIMS[variant]
        self.train_mode = train_mode
        self.use_nir = bool(use_nir)
        self.use_spectral_aux = bool(use_nir if use_spectral_aux is None else (use_nir and use_spectral_aux))
        self.nir_dropout_prob = float(nir_dropout_prob) if self.use_spectral_aux else 0.0
        self.use_encoder_geo = bool(use_encoder_geo)

        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN_RGB).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD_RGB).view(1, 3, 1, 1), persistent=False)

        self.rgb_backbone = self._build_backbone(variant, checkpoint_path)
        self.configure_trainable(train_mode)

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

        self.nir_encoder = (
            NIREncoder(feature_dim=feature_dim, hidden_dim=spectral_hidden_dim)
            if self.use_spectral_aux else None
        )
        self.fusion = (
            RGBNIRFusion(
                feature_dim=feature_dim,
                dropout=dropout,
                alpha_init=spectral_alpha_init,
                alpha_max=spectral_alpha_max,
            )
            if self.use_spectral_aux else None
        )
        self.geo_mlp: Optional[EncoderGeoMLP] = (
            EncoderGeoMLP(out_dim=feature_dim, hidden_dim=256, dropout=dropout, output_mode="bias")
            if self.use_encoder_geo else None
        )
        self.hierarchy_heads = HierarchyHeads(feature_dim, num_level0, num_family, num_genus, num_species)
        self._init_new_layers()

        geo_tag = " +encoder_geo" if self.use_encoder_geo else ""
        if self.use_spectral_aux:
            print(
                f"[Optical ConvNeXt-NIR] {variant} ({train_mode}) + "
                f"NIR CNN native branch + gate fusion alpha<= {spectral_alpha_max}{geo_tag}"
            )
        else:
            print(
                f"[Optical ConvNeXt-NIR] {variant} ({train_mode}) RGB-only{geo_tag}"
            )

    @staticmethod
    def _build_backbone(variant: str, checkpoint_path: str) -> nn.Sequential:
        model = convnext_tiny(weights=None) if variant == "convnext_tiny" else convnext_small(weights=None)
        if checkpoint_path:
            ckpt = Path(checkpoint_path)
            if not ckpt.exists():
                raise FileNotFoundError(f"ConvNeXt checkpoint not found: {checkpoint_path}")
            state = torch.load(str(ckpt), map_location="cpu")
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            own = model.state_dict()
            loadable = {
                k: v for k, v in state.items()
                if k in own and tuple(own[k].shape) == tuple(v.shape)
            }
            skipped = len([k for k in state if k not in loadable])
            msg = model.load_state_dict(loadable, strict=False)
            missing = [k for k in msg.missing_keys if not k.startswith("classifier.")]
            unexpected = list(msg.unexpected_keys)
            if missing or unexpected:
                print(
                    f"[Optical ConvNeXt-NIR] load warning loaded={len(loadable)} "
                    f"skipped={skipped} missing={len(missing)} unexpected={len(unexpected)}"
                )
        return model.features

    def configure_trainable(self, train_mode: str) -> None:
        for p in self.rgb_backbone.parameters():
            p.requires_grad_(False)
        if train_mode == "frozen":
            return
        train_prefixes: Tuple[str, ...]
        if train_mode == "last_stage":
            train_prefixes = ("7.",)
        elif train_mode == "last2_stages":
            train_prefixes = ("5.", "6.", "7.")
        else:
            train_prefixes = tuple(str(i) + "." for i in range(len(self.rgb_backbone)))
        for name, param in self.rgb_backbone.named_parameters():
            if name.startswith(train_prefixes):
                param.requires_grad_(True)

    def _init_new_layers(self) -> None:
        for module in (self.global_proj, self.token_proj):
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def _prepare_rgb(self, images: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(images[:, :3], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False, antialias=True)
        return _finite((x - self.rgb_mean) / self.rgb_std, clamp=8.0)

    def _prepare_nir(self, images: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.use_spectral_aux or self.nir_encoder is None or images.size(1) < 4:
            return None
        nir = torch.nan_to_num(images[:, 3:4], nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        nir_mean = nir.mean(dim=(-2, -1), keepdim=True)
        nir_std = nir.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        nir = torch.clamp((nir - nir_mean) / nir_std, -3.0, 3.0)
        return self.nir_encoder(nir)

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
        if self.training and self.nir_dropout_prob > 0:
            mask = torch.rand(rgb.size(0), device=rgb.device) < self.nir_dropout_prob
            if mask.any():
                rgb[mask, 0] = rgb[mask, 0].mean(dim=(-2, -1), keepdim=True)

        feat_map = _finite(self.rgb_backbone(rgb), clamp=8.0)
        tokens_raw = feat_map.flatten(2).transpose(1, 2)
        global_raw = feat_map.mean(dim=(2, 3))
        global_feat = _finite(self.global_proj(global_raw), clamp=8.0)
        if geo is not None and self.geo_mlp is not None:
            (geo_bias,) = self.geo_mlp(geo, geo_mask)
            global_feat = global_feat + geo_bias
        tokens = _finite(self.token_proj(tokens_raw), clamp=8.0)

        gate_mean = 0.0
        if self.use_spectral_aux and self.nir_encoder is not None and self.fusion is not None:
            nir_feat = self._prepare_nir(images)
            if nir_feat is not None:
                global_feat, gate = self.fusion(global_feat, nir_feat)
                gate_mean = gate.mean().detach().item()

        logits = self.hierarchy_heads(global_feat)
        return {
            "global_feature": global_feat,
            "tokens": tokens,
            "attention_mask": torch.ones(images.size(0), tokens.size(1), device=images.device),
            "modality": "optical",
            "aux_feature": torch.zeros(images.size(0), self.feature_dim, device=images.device),
            "logits": logits,
            "nir_gate_mean": gate_mean,
            "convnext_variant": self.variant,
        }

    def forward_contrastive(self, images, text_data=None, aux_data=None, img_mask=None, aux_mask=None):
        """Compatibility hook for the pure-image V7 trainer.

        Pure-image classification keeps text disabled; SemCLIP wraps this
        encoder separately and supplies the real text/geo tower.
        """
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
            "rgb_convnext": self._count_module_params(self.rgb_backbone),
            "nir_encoder": self._count_module_params(self.nir_encoder),
            "fusion": self._count_module_params(self.fusion),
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
        backbone_lr = backbone_lr or base_lr
        nir_lr = base_lr * 1.5
        groups = [
            {"params": [], "lr": backbone_lr, "name": "convnext_backbone"},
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
