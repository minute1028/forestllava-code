"""Final ForestCLIP SAR image-classification encoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

from forest_clip.model.sar.sar_encoder_v7 import (
    DEFAULT_EFFB0_SAR_CKPT,
    ForestCLIPSAREncoderV7,
)


FINAL_SAR_CLASSIFIER_CHECKPOINT = (
    "artifacts/checkpoints/forestclip_sar/seed42/best_model.pth"
)

@dataclass(frozen=True)
class ForestCLIPSARFinalConfig:
    """Final SAR classifier architecture defaults."""

    feature_dim: int = 1280
    mid_channels: int = 256
    dropout: float = 0.0
    num_level0: int = 4
    num_family: int = 23
    num_genus: int = 37
    num_species: int = 50
    use_text_contrastive: bool = False
    resize_to: int = 224
    use_learned_resize: bool = False
    use_speckle_norm: bool = True
    use_sar_prior: bool = False
    center_weighted_prior: bool = True
    use_center_spatial_dropout: bool = False
    center_spatial_dropout: float = 0.0
    resize_mode: str = "bicubic"
    train_rotate90: bool = False
    rotate_after_resize: bool = False
    baseline_feature_projector: bool = False
    init_from_effb0_baseline: str | None = DEFAULT_EFFB0_SAR_CKPT
    use_simple_cnn: bool = False
    simple_cnn_dim: int = 128
    use_decur_sar: bool = False
    decur_sar_out_dim: int = 512
    decur_lora_r: int = 4
    decur_train_mode: str = "lora"
    use_center_pool: bool = False
    center_pool_strength: float = 0.16
    center_pool_residual_scale: float = 0.035
    use_encoder_geo: bool = False

    def to_kwargs(self) -> Dict[str, Any]:
        return asdict(self)


class ForestCLIPSARFinal(ForestCLIPSAREncoderV7):
    """ForestCLIP SAR classifier final version.

    Structure: EfficientNet-B0 two-channel VV/VH backbone, baseline-aligned
    SAR dB normalization, bicubic resize, and optional warm start from the
    strongest SAR classifier baseline.
    """

    official_name = "ForestCLIP-SAR"
    final_checkpoint = FINAL_SAR_CLASSIFIER_CHECKPOINT

    def __init__(
        self,
        config: ForestCLIPSARFinalConfig | None = None,
        **overrides: Any,
    ) -> None:
        kwargs = (config or ForestCLIPSARFinalConfig()).to_kwargs()
        kwargs.update(overrides)
        super().__init__(**kwargs)


def build_forestclip_sar_final(**overrides: Any) -> ForestCLIPSARFinal:
    """Build the final SAR classifier with optional explicit overrides."""

    return ForestCLIPSARFinal(**overrides)


__all__ = [
    "FINAL_SAR_CLASSIFIER_CHECKPOINT",
    "ForestCLIPSARFinal",
    "ForestCLIPSARFinalConfig",
    "build_forestclip_sar_final",
]
