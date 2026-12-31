"""Final ForestCLIP MSI image-classification encoder.

The MSI encoder uses PixelSpectral/Perceiver features as the main branch and
DeCUR RN50-MS as a bounded auxiliary branch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

from forestllava.stage1_single_modal.msi.spectral_set_encoder import (
    DEFAULT_DECUR_MSI_CKPT,
    ForestMSISpectralSetEncoder,
)


FINAL_MSI_CLASSIFIER_CHECKPOINT = (
    "checkpoints/stage1/msi.pth"
)


@dataclass(frozen=True)
class ForestCLIPMSIFinalConfig:
    """Final MSI classifier architecture defaults."""

    in_channels: int = 12
    feature_dim: int = 512
    pixel_embed_dim: int = 256
    use_indices: bool = True
    use_multiscale_conv: bool = True
    decur_alpha_init: float = 0.20
    decur_alpha_max: float = 0.35
    perceiver_queries: int = 4
    perceiver_layers: int = 2
    perceiver_heads: int = 4
    band_dropout: float = 0.02
    index_dropout: float = 0.01
    spectral_noise_std: float = 0.002
    geo_augment_prob: float = 0.20
    brightness_range: tuple[float, float] = (0.95, 1.05)
    contrast_range: tuple[float, float] = (0.98, 1.02)
    dropout: float = 0.05
    num_level0: int = 4
    num_family: int = 23
    num_genus: int = 37
    num_species: int = 50
    use_text_contrastive: bool = False
    checkpoint_path: str | None = None
    decur_checkpoint_path: str = DEFAULT_DECUR_MSI_CKPT
    decur_load_pretrained: bool = True
    decur_train_mode: str = "lora"
    decur_resize_to: int = 224
    decur_lora_r: int = 4
    decur_lora_alpha: float = 8.0
    decur_lora_dropout: float = 0.05
    decur_lora_scope: str = "layer3_layer4"
    use_decur_aux: bool = True
    only_decur: bool = False
    use_center_pool: bool = False
    center_pool_strength: float = 0.35
    center_pool_residual_scale: float = 0.15
    use_center_input_prior: bool = False
    center_input_strength: float = 0.12
    use_center_token_dropout: bool = False
    center_token_dropout: float = 0.0
    use_encoder_geo: bool = False
    use_trait_tokens: bool = False
    use_band_stat_tokens: bool = False
    input_norm: str = "clip_0_10000"
    decur_input_norm: str = "same"

    def to_kwargs(self) -> Dict[str, Any]:
        return asdict(self)


class ForestCLIPMSIFinal(ForestMSISpectralSetEncoder):
    """ForestCLIP MSI classifier final version."""

    official_name = "ForestCLIP-MSI"
    final_checkpoint = FINAL_MSI_CLASSIFIER_CHECKPOINT

    def __init__(
        self,
        config: ForestCLIPMSIFinalConfig | None = None,
        **overrides: Any,
    ) -> None:
        kwargs = (config or ForestCLIPMSIFinalConfig()).to_kwargs()
        kwargs.update(overrides)
        super().__init__(**kwargs)


def build_forestclip_msi_final(**overrides: Any) -> ForestCLIPMSIFinal:
    """Build the final MSI classifier with optional explicit overrides."""

    return ForestCLIPMSIFinal(**overrides)


__all__ = [
    "FINAL_MSI_CLASSIFIER_CHECKPOINT",
    "ForestCLIPMSIFinal",
    "ForestCLIPMSIFinalConfig",
    "build_forestclip_msi_final",
]
