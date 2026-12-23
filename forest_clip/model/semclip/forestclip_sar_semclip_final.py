"""Final ForestCLIP SAR SemCLIP model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict

from forest_clip.model.sar.forestclip_sar_final import (
    ForestCLIPSARFinal,
    ForestCLIPSARFinalConfig,
)
from forest_clip.model.semclip.sar_semclip import ForestSARSemCLIP


FINAL_SAR_SEMCLIP_CHECKPOINT = (
    "artifacts/checkpoints/forestclip_semclip/seed42/sar/best_model.pth"
)


@dataclass(frozen=True)
class ForestCLIPSARSemCLIPImageConfig(ForestCLIPSARFinalConfig):
    """SAR image encoder defaults used by the final SemCLIP model."""

    dropout: float = 0.05
    init_from_effb0_baseline: str | None = None


@dataclass(frozen=True)
class ForestCLIPSARSemCLIPFinalConfig:
    """Final SAR text-image alignment defaults."""

    image_feature_dim: int = 1280
    ggt_checkpoint_path: str = "artifacts/pretrained/GGTClip/GGT_6M.pth"
    clip_model_name: str = "artifacts/pretrained/CLIP/clip-vit-base-patch16"
    embed_dim: int = 512
    local_files_only: bool = True
    tune_text: str = "frozen"
    tune_geo: str = "frozen"
    dropout: float = 0.05
    prompt_style: str = "sentence"
    text_context_mode: str = "sentence"
    taxonomy_weight: float = 1.0
    description_weight: float = 0.0
    geo_scale_init: float = 0.08
    geo_scale_max: float = 0.30
    use_context_geo: bool = False
    context_geo_fusion_mode: str = "ggt_concat"
    use_image_geo_fusion: bool = True
    image_geo_fusion_mode: str = "ggt_concat"
    freeze_image_geo_auxiliary: bool = True
    image_projector_type: str = "mlp"
    num_level0: int = 4
    num_family: int = 23
    num_genus: int = 37
    num_species: int = 50

    def to_kwargs(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ForestCLIPSARRankFinalConfig:
    """Final SAR rank-loss policy.

    For 200-class extensions, ``for_class_count(200)`` widens only Top-K and
    leaves weight/objective/structure unchanged.
    """

    rank_objective: str = "sar_stable_topk"
    rank_sharp_weight: float = 0.06
    rank_sharp_margin: float = 0.025
    rank_sharp_topk: int = 5
    rank_dynamic_topk_ratio: float = 0.05
    rank_dynamic_topk_min: int = 5
    rank_dynamic_topk_max: int = 10
    rank_sharp_start_epoch: int = 6
    rank_sharp_curriculum_epochs: int = 10
    rank_sharp_scopes: str = "topk,family,level0"
    rank_sharp_scope_weights: str = "1.0,0.15,0.10"
    rank_loss_transform: str = "none"
    rank_loss_transform_tau: float = 0.10

    def for_class_count(self, num_species: int) -> "ForestCLIPSARRankFinalConfig":
        if int(num_species) <= 50:
            return self
        return replace(self, rank_sharp_topk=-1)


class ForestCLIPSARSemCLIPFinal(ForestSARSemCLIP):
    """ForestCLIP SAR SemCLIP final version."""

    official_name = "ForestCLIP-SAR"
    final_checkpoint = FINAL_SAR_SEMCLIP_CHECKPOINT
    rank_policy = ForestCLIPSARRankFinalConfig()

    def __init__(
        self,
        image_encoder: ForestCLIPSARFinal | None = None,
        image_config: ForestCLIPSARSemCLIPImageConfig | None = None,
        config: ForestCLIPSARSemCLIPFinalConfig | None = None,
        **overrides: Any,
    ) -> None:
        model = image_encoder or ForestCLIPSARFinal(image_config or ForestCLIPSARSemCLIPImageConfig())
        kwargs = (config or ForestCLIPSARSemCLIPFinalConfig()).to_kwargs()
        kwargs.update(overrides)
        super().__init__(image_encoder=model, **kwargs)


def build_forestclip_sar_semclip_final(**overrides: Any) -> ForestCLIPSARSemCLIPFinal:
    """Build final SAR SemCLIP model."""

    return ForestCLIPSARSemCLIPFinal(**overrides)


__all__ = [
    "FINAL_SAR_SEMCLIP_CHECKPOINT",
    "ForestCLIPSARRankFinalConfig",
    "ForestCLIPSARSemCLIPFinal",
    "ForestCLIPSARSemCLIPFinalConfig",
    "ForestCLIPSARSemCLIPImageConfig",
    "build_forestclip_sar_semclip_final",
]
