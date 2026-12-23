"""Shared context/projector blocks for current ForestCLIP fusion models.

These blocks are used by V0A/V0B/MoE current fusion paths.  They live in the
fusion package so active models do not depend on historical MoE V1 modules for
small reusable utilities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from third_party.geotreeclip.models import AuxiliaryEncoder


def _finite(x: torch.Tensor, clamp: float = 8.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=clamp, neginf=-clamp).clamp(-clamp, clamp)


class ModalityProjector(nn.Module):
    """Project one modality's native feature dimension to a common dimension."""

    def __init__(self, in_dim: int, out_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        hidden = max(in_dim, out_dim)
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.proj(_finite(x, clamp=8.0))
        if self.in_dim == self.out_dim:
            return _finite(x + self.scale * projected, clamp=8.0)
        return _finite(projected, clamp=8.0)


class GeoContextEncoder(nn.Module):
    """27-dim geo auxiliary input to four context tokens.

    Output tokens are `[global, position, terrain, climate]`, each with
    `out_dim` channels.  When a GGT checkpoint is provided, its pretrained
    auxiliary encoder is loaded and kept frozen as an additional residual path.
    """

    GROUPS = {"pos": (0, 3), "terrain": (3, 8), "climate": (8, 27)}

    def __init__(
        self,
        input_dim: int = 27,
        hidden_dim: int = 256,
        out_dim: int = 512,
        ggt_aux_checkpoint: Optional[str] = None,
    ):
        super().__init__()
        assert input_dim == 27, f"GeoContextEncoder expects 27-dim input, got {input_dim}"
        self.ggt_aux_checkpoint = ggt_aux_checkpoint or ""

        self.pos_norm = nn.LayerNorm(3)
        self.terrain_norm = nn.LayerNorm(5)
        self.climate_norm = nn.LayerNorm(19)

        self.pos_mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.terrain_mlp = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.climate_mlp = nn.Sequential(
            nn.Linear(19, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.group_missing = nn.Parameter(torch.randn(3, hidden_dim) * 0.02)

        self.pos_proj = nn.Linear(hidden_dim, out_dim)
        self.terrain_proj = nn.Linear(hidden_dim, out_dim)
        self.climate_proj = nn.Linear(hidden_dim, out_dim)
        self.global_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, out_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(out_dim, out_dim),
        )

        self.ggt_auxiliary_encoder = AuxiliaryEncoder(hidden_dim=256, out_dim=256)
        self.ggt_aux_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.ggt_aux_load_info = self._load_ggt_auxiliary_weights(ggt_aux_checkpoint)
        for p in self.ggt_auxiliary_encoder.parameters():
            p.requires_grad_(False)

    def _load_ggt_auxiliary_weights(self, checkpoint_path: Optional[str]) -> Dict[str, int | str]:
        info: Dict[str, int | str] = {"loaded": 0, "skipped": 0, "checkpoint": checkpoint_path or ""}
        if not checkpoint_path:
            info["reason"] = "not_provided"
            return info
        if not Path(checkpoint_path).exists():
            info["reason"] = "checkpoint_not_found"
            return info
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        sd = ckpt.get("model_state_dict", ckpt)
        own = self.ggt_auxiliary_encoder.state_dict()
        loadable = {}
        skipped = 0
        prefix = "auxiliary_encoder."
        for key, value in sd.items():
            if not key.startswith(prefix):
                continue
            target = key[len(prefix):]
            if target in own and tuple(value.shape) == tuple(own[target].shape):
                loadable[target] = value
            else:
                skipped += 1
        self.ggt_auxiliary_encoder.load_state_dict(loadable, strict=False)
        info["loaded"] = len(loadable)
        info["skipped"] = skipped
        return info

    def _encode_group(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        norm: nn.LayerNorm,
        mlp: nn.Sequential,
        missing: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = mlp(norm(x))
        if mask is None:
            return h, torch.ones(x.size(0), 1, device=x.device, dtype=torch.bool)
        valid = mask.float().mean(dim=-1, keepdim=True) > 0
        h = torch.where(valid, h, missing.unsqueeze(0).expand_as(h))
        return h, valid

    def forward(self, geo_raw: torch.Tensor, geo_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        pos = geo_raw[:, 0:3]
        terrain = geo_raw[:, 3:8]
        climate = geo_raw[:, 8:27]

        pos_h, _ = self._encode_group(
            pos,
            geo_mask[:, 0:3] if geo_mask is not None else None,
            self.pos_norm,
            self.pos_mlp,
            self.group_missing[0],
        )
        terrain_h, _ = self._encode_group(
            terrain,
            geo_mask[:, 3:8] if geo_mask is not None else None,
            self.terrain_norm,
            self.terrain_mlp,
            self.group_missing[1],
        )
        climate_h, _ = self._encode_group(
            climate,
            geo_mask[:, 8:27] if geo_mask is not None else None,
            self.climate_norm,
            self.climate_mlp,
            self.group_missing[2],
        )

        geo_global = self.global_proj(torch.cat([pos_h, terrain_h, climate_h], dim=-1))
        if self.ggt_aux_load_info.get("loaded", 0):
            aux = torch.cat([pos, terrain, climate], dim=-1)
            geo_global = geo_global + self.ggt_aux_proj(self.ggt_auxiliary_encoder(aux))
        return torch.stack(
            [
                geo_global,
                self.pos_proj(pos_h),
                self.terrain_proj(terrain_h),
                self.climate_proj(climate_h),
            ],
            dim=1,
        )
