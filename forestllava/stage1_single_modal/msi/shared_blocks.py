"""Shared MSI spectral blocks used by current and historical encoders."""

from __future__ import annotations

import torch
import torch.nn as nn


# Sentinel-2 12-band order used by the GGT-style MSI pipeline:
# B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12,B1,B9.
_BLUE = 0
_GREEN = 1
_RED = 2
_RE1 = 3
_RE3 = 5
_NIR = 6
_SWIR2 = 9


class SpectralIndices(nn.Module):
    """Compute eight vegetation/water/burn spectral indices for each MSI pixel."""

    def __init__(self):
        super().__init__()
        self.num_indices = 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 36, 12]
        Returns:
            indices: [B, 36, 8]
        """
        blue = x[:, :, _BLUE]
        green = x[:, :, _GREEN]
        red = x[:, :, _RED]
        nir = x[:, :, _NIR]
        swir2 = x[:, :, _SWIR2]
        re1 = x[:, :, _RE1]
        re3 = x[:, :, _RE3]

        eps = 1e-8
        ndvi = (nir - red) / (nir + red + eps)
        ndwi = (green - nir) / (green + nir + eps)
        nbr = (nir - swir2) / (nir + swir2 + eps)
        evi = 2.5 * (nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0 + eps)
        savi = (nir - red) / (nir + red + 0.5 + eps) * 1.5
        re_ratio = re3 / (re1 + eps)
        swir_nir = swir2 / (nir + eps)
        ndre = (nir - re1) / (nir + re1 + eps)

        indices = torch.stack([ndvi, ndwi, nbr, evi, savi, re_ratio, swir_nir, ndre], dim=-1)
        return torch.clamp(indices, -5.0, 5.0)


class SpatialPositionEncoding(nn.Module):
    """2D learnable position embeddings for the 6x6 MSI pixel grid."""

    def __init__(self, grid_size: int = 6, embed_dim: int = 256):
        super().__init__()
        self.row_embed = nn.Parameter(torch.randn(grid_size, embed_dim // 2) * 0.02)
        self.col_embed = nn.Parameter(torch.randn(grid_size, embed_dim // 2) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add a [G*G, D] position lookup to [B, G*G, D] pixel features."""
        grid = self.row_embed.size(0)
        row = self.row_embed.unsqueeze(1).expand(grid, grid, -1)
        col = self.col_embed.unsqueeze(0).expand(grid, grid, -1)
        pos = torch.cat([row, col], dim=-1).reshape(grid * grid, x.size(-1))
        return x + pos.unsqueeze(0).to(dtype=x.dtype, device=x.device)


class PerceiverPooling(nn.Module):
    """Aggregate 36 MSI pixel embeddings with learnable Perceiver queries."""

    def __init__(
        self,
        embed_dim: int = 256,
        out_dim: int = 512,
        num_queries: int = 6,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        grid_size: int = 6,
        use_position_encoding: bool = True,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.use_position_encoding = use_position_encoding
        self.pos_encoding = SpatialPositionEncoding(grid_size, embed_dim) if use_position_encoding else None

        self.queries = nn.Parameter(torch.randn(1, num_queries, embed_dim) * 0.02)
        self.cross_attn = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.self_attn = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norm_cross = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
        self.norm_self = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
        self.norm_kv = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
        self.ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * 2, embed_dim),
            )
            for _ in range(num_layers)
        ])
        self.norm_ffn = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(embed_dim * num_queries),
            nn.Linear(embed_dim * num_queries, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, pixel_embeds: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_embeds: [B, 36, embed_dim]
        Returns:
            global_feature: [B, out_dim]
        """
        if self.pos_encoding is not None:
            expected = self.pos_encoding.row_embed.size(0) * self.pos_encoding.row_embed.size(0)
            if pixel_embeds.size(1) == expected:
                pixel_embeds = self.pos_encoding(pixel_embeds)
            elif pixel_embeds.size(1) > expected:
                # Extra non-spatial spectral trait tokens are appended after
                # the 6x6 pixel tokens; only the pixel grid receives 2D PE.
                spatial = self.pos_encoding(pixel_embeds[:, :expected])
                pixel_embeds = torch.cat([spatial, pixel_embeds[:, expected:]], dim=1)
        queries = self.queries.expand(pixel_embeds.size(0), -1, -1)
        kv = pixel_embeds

        for i in range(len(self.cross_attn)):
            kv_normed = self.norm_kv[i](kv)
            attn_out, _ = self.cross_attn[i](
                self.norm_cross[i](queries),
                kv_normed,
                kv_normed,
            )
            queries = queries + self.dropout(attn_out)

            self_out, _ = self.self_attn[i](
                self.norm_self[i](queries),
                queries,
                queries,
            )
            queries = queries + self.dropout(self_out)
            queries = queries + self.dropout(self.ffn[i](self.norm_ffn[i](queries)))

        return self.out_proj(queries.reshape(pixel_embeds.size(0), -1))
