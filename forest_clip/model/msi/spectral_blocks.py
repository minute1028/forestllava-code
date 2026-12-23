"""Reusable spectral encoders and augmentations for MSI inputs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleSpectralConv(nn.Module):
    """Apply multi-scale one-dimensional spectral convolutions to the 12 raw MSI bands."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.conv3 = nn.Conv1d(1, out_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(1, out_dim, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(1, out_dim, kernel_size=7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*N, 12]
        x = x.unsqueeze(1)
        return torch.cat([
            F.gelu(self.conv3(x)).mean(dim=-1),
            F.gelu(self.conv5(x)).mean(dim=-1),
            F.gelu(self.conv7(x)).mean(dim=-1),
        ], dim=-1)


class BandDropout(nn.Module):
    """Apply separate dropout to raw spectral bands and spectral indices."""

    def __init__(self, drop_prob: float = 0.05, raw_channels: int = 12, index_drop_prob: float = 0.02):
        super().__init__()
        self.drop_prob = drop_prob
        self.raw_channels = raw_channels
        self.index_drop_prob = index_drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or (self.drop_prob <= 0 and self.index_drop_prob <= 0):
            return x
        B, _, C = x.shape
        raw_c = min(self.raw_channels, C)
        idx_c = max(C - raw_c, 0)
        raw_mask = torch.rand(B, 1, raw_c, device=x.device) > self.drop_prob
        if idx_c > 0:
            idx_mask = torch.rand(B, 1, idx_c, device=x.device) > self.index_drop_prob
            mask = torch.cat([raw_mask, idx_mask], dim=-1)
        else:
            mask = raw_mask
        return x * mask.float()


class SpectralNoise(nn.Module):
    def __init__(self, noise_std: float = 0.005):
        super().__init__()
        self.noise_std = noise_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.noise_std <= 0:
            return x
        return x + torch.randn_like(x) * self.noise_std


class GeometricAugment(nn.Module):
    def __init__(self, prob: float = 0.5):
        super().__init__()
        self.prob = prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.prob <= 0:
            return x
        out = []
        for xi in x:
            xi = xi.unsqueeze(0)
            k = int(torch.randint(0, 4, ()).item())
            if k:
                xi = torch.rot90(xi, k, dims=[-2, -1])
            if torch.rand(()) < self.prob:
                xi = torch.flip(xi, dims=[-1])
            if torch.rand(()) < self.prob:
                xi = torch.flip(xi, dims=[-2])
            out.append(xi)
        return torch.cat(out, dim=0)


class BrightnessContrastJitter(nn.Module):
    def __init__(self, brightness_range=(0.90, 1.10), contrast_range=(0.95, 1.05)):
        super().__init__()
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        B = x.size(0)
        b = torch.empty(B, 1, 1, device=x.device).uniform_(*self.brightness_range)
        c = torch.empty(B, 1, 1, device=x.device).uniform_(*self.contrast_range)
        mean = x.mean(dim=(1, 2), keepdim=True)
        return ((x - mean) * c + mean) * b


class PixelSpectralEncoder(nn.Module):
    """Encode pixel-level MSI features with raw-band convolutions, an index MLP, and a shared MLP."""

    def __init__(
        self,
        raw_channels: int = 12,
        index_channels: int = 8,
        embed_dim: int = 256,
        dropout: float = 0.1,
        use_multiscale_conv: bool = True,
    ):
        super().__init__()
        self.raw_channels = raw_channels
        self.index_channels = index_channels
        self.raw_norm = nn.LayerNorm(raw_channels)
        self.use_multiscale_conv = use_multiscale_conv
        if use_multiscale_conv:
            self.raw_conv = MultiScaleSpectralConv(out_dim=64)
            raw_dim = 192
        else:
            self.raw_conv = None
            raw_dim = raw_channels
        if index_channels > 0:
            self.index_mlp = nn.Sequential(
                nn.LayerNorm(index_channels),
                nn.Linear(index_channels, 64),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            idx_dim = 64
        else:
            self.index_mlp = None
            idx_dim = 0
        in_dim = raw_dim + idx_dim
        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, spectra: torch.Tensor) -> torch.Tensor:
        # spectra: [B,36,12(+8)]
        B, N, C = spectra.shape
        raw = self.raw_norm(spectra[..., :self.raw_channels])
        if self.raw_conv is not None:
            raw_feat = self.raw_conv(raw.reshape(B * N, self.raw_channels)).reshape(B, N, -1)
        else:
            raw_feat = raw
        idx = spectra[..., self.raw_channels:]
        if self.index_mlp is not None and idx.numel() > 0:
            feat = torch.cat([raw_feat, self.index_mlp(idx)], dim=-1)
        else:
            feat = raw_feat
        feat = self.encoder(feat)
        return feat + self.residual(feat)
