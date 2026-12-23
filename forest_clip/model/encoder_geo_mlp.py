"""EncoderGeoMLP — per-encoder geo injection module.

Encodes 27-dim geo coordinates into a modulation signal that is injected
*inside* each encoder's feature extraction pipeline, so that geo context
participates in the iterative representation building rather than being
applied only after features are fully formed.

Each encoder gets its own EncoderGeoMLP instance with the appropriate
output dimension and injection style.  The module is designed to be
zero-initialized for stable training start.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _finite(x: torch.Tensor, clamp: float = 8.0) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=clamp, neginf=-clamp).clamp(-clamp, clamp)


class EncoderGeoMLP(nn.Module):
    """27-dim geo → encoder-level modulation embedding.

    Args:
        out_dim: Output embedding dimension (encoder-specific).
        hidden_dim: Internal hidden dimension (default 256).
        dropout: Dropout rate for MLP hidden layers.
        output_mode: How the embedding is applied.
            - "bias": Single additive bias vector (for [CLS] token, global features).
            - "film": FiLM-style (gamma, beta) pair for channel-wise modulation.
            - "spatial_bias": Per-channel additive bias broadcast over spatial dims.
    """

    def __init__(
        self,
        out_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        output_mode: str = "bias",
        scale_init: float = 0.02,
    ):
        super().__init__()
        if output_mode not in ("bias", "film", "spatial_bias"):
            raise ValueError(f"Unknown output_mode: {output_mode}")
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.output_mode = output_mode

        # Input normalization for 27-dim geo (mixed units: degrees, metres, etc.)
        self.input_norm = nn.LayerNorm(27)

        self.mlp = nn.Sequential(
            nn.Linear(27, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        if output_mode == "bias":
            self.head = nn.Linear(hidden_dim, out_dim)
        elif output_mode == "film":
            # Output gamma and beta
            self.head = nn.Linear(hidden_dim, out_dim * 2)
        elif output_mode == "spatial_bias":
            self.head = nn.Linear(hidden_dim, out_dim)

        # Zero-initialize output projection: geo contribution starts at zero.
        # Keep the scale slightly non-zero so newly enabled encoder-geo modules
        # receive gradients through the zero-initialized head on the first step.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # Small learnable scale to gate the geo contribution.
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(
        self,
        geo: torch.Tensor,
        geo_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """Encode geo coordinates into modulation signal.

        Args:
            geo: (B, 27) float tensor of geo coordinates.
            geo_mask: (B, 27) float tensor, 1.0 = valid, 0.0 = missing.

        Returns:
            Tuple of tensors depending on output_mode:
            - "bias": (bias,) where bias is (B, out_dim)
            - "film": (gamma, beta) each (B, out_dim)
            - "spatial_bias": (bias,) where bias is (B, out_dim)
        """
        if geo_mask is not None:
            geo = geo * geo_mask.to(geo.dtype)

        x = self.input_norm(geo)
        x = self.mlp(x)
        out = self.head(x)

        # Apply learnable scale (tanh-gated, range [-1, 1], starts at 0).
        scale = torch.tanh(self.scale)

        if self.output_mode == "bias":
            return (_finite(out * scale, clamp=4.0),)
        elif self.output_mode == "film":
            gamma, beta = out.chunk(2, dim=-1)
            gamma = torch.tanh(gamma) * scale  # range [-1, 1] at scale
            beta = beta * scale
            return (
                _finite(gamma, clamp=4.0),
                _finite(beta, clamp=4.0),
            )
        elif self.output_mode == "spatial_bias":
            return (_finite(out * scale, clamp=4.0),)
        else:
            raise ValueError(f"Unknown output_mode: {self.output_mode}")

    def extra_repr(self) -> str:
        return (
            f"out_dim={self.out_dim}, hidden_dim={self.hidden_dim}, "
            f"output_mode={self.output_mode}"
        )
