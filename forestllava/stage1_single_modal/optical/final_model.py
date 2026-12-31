"""ForestCLIP optical image-classification encoder.

The encoder uses the DINOv3 RGB backbone with the native-resolution NIR branch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

from forestllava.stage1_single_modal.optical.dinov3_nir_encoder import (
    DEFAULT_DINOV3_VITL16_DIR,
    ForestOpticalDINOv3NIR,
)


FINAL_OPTICAL_CLASSIFIER_CHECKPOINT = (
    "checkpoints/stage1/optical.pth"
)


@dataclass(frozen=True)
class ForestCLIPOpticalFinalConfig:
    """Final optical classifier architecture defaults."""

    model_name: str = "vit_large_patch16_dinov3.sat493m"
    checkpoint_path: str = DEFAULT_DINOV3_VITL16_DIR
    input_size: int = 224
    feature_dim: int = 768
    num_level0: int = 4
    num_family: int = 23
    num_genus: int = 37
    num_species: int = 50
    dropout: float = 0.05
    train_mode: str = "lora"
    lora_r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    unfreeze_blocks: int = 0
    use_nir: bool = True
    use_spectral_aux: bool = True
    spectral_alpha_init: float = 0.03
    spectral_alpha_max: float = 0.15
    spectral_hidden_dim: int = 64
    nir_dropout_prob: float = 0.10
    nir_fusion_mode: str = "spectral_residual"
    use_nir_indices: bool = True
    use_center_pool: bool = False
    center_pool_strength: float = 0.20
    center_pool_residual_scale: float = 0.05
    use_encoder_geo: bool = False
    load_pretrained: bool = True
    require_pretrained: bool = True

    def to_kwargs(self) -> Dict[str, Any]:
        return asdict(self)


class ForestCLIPOpticalFinal(ForestOpticalDINOv3NIR):
    """ForestCLIP optical classifier final version.

    Structure: DINOv3 SAT RGB ViT main branch plus native-resolution NIR CNN,
    with bounded spectral-residual fusion.  The class name is stable for final
    paper code, while the module internals stay compatible with the V7
    checkpoint parameter names.
    """

    official_name = "ForestCLIP-Optical"
    final_checkpoint = FINAL_OPTICAL_CLASSIFIER_CHECKPOINT

    def __init__(
        self,
        config: ForestCLIPOpticalFinalConfig | None = None,
        **overrides: Any,
    ) -> None:
        kwargs = (config or ForestCLIPOpticalFinalConfig()).to_kwargs()
        kwargs.update(overrides)
        super().__init__(**kwargs)


def build_forestclip_optical_final(**overrides: Any) -> ForestCLIPOpticalFinal:
    """Build the final optical classifier with optional explicit overrides."""

    return ForestCLIPOpticalFinal(**overrides)


__all__ = [
    "FINAL_OPTICAL_CLASSIFIER_CHECKPOINT",
    "ForestCLIPOpticalFinal",
    "ForestCLIPOpticalFinalConfig",
    "build_forestclip_optical_final",
]
