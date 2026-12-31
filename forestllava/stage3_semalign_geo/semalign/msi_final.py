"""Final ForestCLIP MSI SemCLIP model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict

from forestllava.stage1_single_modal.msi.final_model import (
    ForestCLIPMSIFinal,
    ForestCLIPMSIFinalConfig,
)
from forestllava.stage3_semalign_geo.semalign.msi import ForestMSISharpBroadSemCLIP


FINAL_MSI_SEMCLIP_CHECKPOINT = (
    "checkpoints/stage3/semalign/msi.pth"
)


@dataclass(frozen=True)
class ForestCLIPMSISemCLIPImageConfig(ForestCLIPMSIFinalConfig):
    """MSI image encoder defaults used by the final SemCLIP model.

    The DeCUR branch keeps the Stage-1 architecture but is initialized from the
    Stage-1 project checkpoint, not upstream DeCUR weights.
    """

    perceiver_queries: int = 8
    band_dropout: float = 0.008
    index_dropout: float = 0.004
    spectral_noise_std: float = 0.0008
    geo_augment_prob: float = 0.0
    use_trait_tokens: bool = True
    use_band_stat_tokens: bool = True
    decur_load_pretrained: bool = False


@dataclass(frozen=True)
class ForestCLIPMSISemCLIPFinalConfig:
    """Final MSI text-image alignment defaults."""

    image_feature_dim: int = 512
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
    use_msi_branch_alignment: bool = True
    msi_branch_gate_mode: str = "mlp"
    msi_branch_feature_dim: int = 512
    msi_branch_delta_scale_init: float = 0.08
    msi_branch_delta_scale_max: float = 0.20
    msi_branch_reliability_temperature: float = 1.0
    msi_branch_min_main_weight: float = 0.0
    msi_branch_min_spectral_weight: float = 0.0
    msi_branch_max_decur_weight: float = 1.0
    msi_semantic_fusion_mode: str = "spectral_feature_anchor_decur_residual"
    msi_semantic_decur_residual_init: float = 0.015
    msi_semantic_decur_residual_max: float = 0.055
    msi_semantic_spectral_residual_init: float = 0.0
    msi_semantic_spectral_residual_max: float = 0.0
    use_msi_semantic_late_interaction: bool = True
    msi_late_interaction_weight: float = 0.055
    msi_late_interaction_loss_weight: float = 0.035
    msi_multi_view_retrieval_weight: float = 0.0
    msi_multi_view_loss_weight: float = 0.0
    msi_multi_view_spectral_weight: float = 0.5
    msi_multi_view_decur_weight: float = 0.25
    num_level0: int = 4
    num_family: int = 23
    num_genus: int = 37
    num_species: int = 50
    msi_broad_decur_weight: float = 0.42
    msi_broad_spectral_weight: float = 0.32
    msi_broad_late_weight: float = 0.26
    msi_broad_residual_scale_init: float = 0.12
    msi_broad_residual_scale_max: float = 0.30
    msi_broad_top1_bias: float = 0.018
    msi_broad_gate_temperature: float = 0.085

    def to_kwargs(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ForestCLIPMSIRankFinalConfig:
    """Final MSI rank-loss policy.

    For 50 classes this reproduces the official V15 SharpBroad setting.
    For 200 classes, use ``for_class_count(200)`` to widen only Top-K while
    preserving the same loss weights/objective and architecture.
    """

    rank_objective: str = "msi_listwise_hier_guard"
    rank_sharp_weight: float = 0.035
    rank_sharp_margin: float = 0.022
    rank_sharp_topk: int = 5
    rank_dynamic_topk_ratio: float = 0.05
    rank_dynamic_topk_min: int = 5
    rank_dynamic_topk_max: int = 10
    rank_sharp_start_epoch: int = 6
    rank_sharp_curriculum_epochs: int = 10
    rank_sharp_scopes: str = "topk,genus,family,level0"
    rank_sharp_scope_weights: str = "1.0,0.26,0.22,0.06"
    rank_listwise_weight: float = 0.34
    rank_listwise_temperature: float = 0.09
    rank_top1_guard_weight: float = 0.25
    rank_top1_guard_margin: float = 0.01
    rank_loss_transform: str = "log1p"
    rank_loss_transform_tau: float = 0.12
    msi_rank_target: str = "retrieval"
    msi_branch_preserve_weight: float = 0.035
    msi_preserve_loss_transform: str = "square"
    msi_broad_loss_weight: float = 1.0
    msi_broad_top5_weight: float = 0.18
    msi_broad_hier_weight: float = 0.10
    msi_broad_preserve_weight: float = 0.12
    msi_broad_entropy_weight: float = 0.02

    def for_class_count(self, num_species: int) -> "ForestCLIPMSIRankFinalConfig":
        if int(num_species) <= 50:
            return self
        return replace(self, rank_sharp_topk=-1)


class ForestCLIPMSISemCLIPFinal(ForestMSISharpBroadSemCLIP):
    """ForestCLIP MSI SemCLIP final version.

    Structure: spectral-main image embedding for Top-1, DeCUR/local/token broad
    evidence as bounded retrieval-logit residual for Top-5.
    """

    official_name = "ForestCLIP-MSI"
    final_checkpoint = FINAL_MSI_SEMCLIP_CHECKPOINT
    rank_policy = ForestCLIPMSIRankFinalConfig()

    def __init__(
        self,
        image_encoder: ForestCLIPMSIFinal | None = None,
        image_config: ForestCLIPMSISemCLIPImageConfig | None = None,
        config: ForestCLIPMSISemCLIPFinalConfig | None = None,
        **overrides: Any,
    ) -> None:
        model = image_encoder or ForestCLIPMSIFinal(image_config or ForestCLIPMSISemCLIPImageConfig())
        kwargs = (config or ForestCLIPMSISemCLIPFinalConfig()).to_kwargs()
        kwargs.update(overrides)
        super().__init__(image_encoder=model, **kwargs)


def build_forestclip_msi_semclip_final(**overrides: Any) -> ForestCLIPMSISemCLIPFinal:
    """Build final MSI SemCLIP model."""

    return ForestCLIPMSISemCLIPFinal(**overrides)


__all__ = [
    "FINAL_MSI_SEMCLIP_CHECKPOINT",
    "ForestCLIPMSIRankFinalConfig",
    "ForestCLIPMSISemCLIPFinal",
    "ForestCLIPMSISemCLIPFinalConfig",
    "ForestCLIPMSISemCLIPImageConfig",
    "build_forestclip_msi_semclip_final",
]
