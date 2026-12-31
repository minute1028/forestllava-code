"""Final ForestCLIP optical SemCLIP model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

from forestllava.stage1_single_modal.optical.final_model import ForestCLIPOpticalFinalConfig
from forestllava.stage1_single_modal.optical.dinov3_nir_encoder import ForestOpticalDINOv3NIR
from forestllava.stage3_semalign_geo.semalign.optical import ForestOpticalSemCLIP


FINAL_OPTICAL_SEMCLIP_CHECKPOINT = (
    "checkpoints/stage3/semalign/optical.pth"
)


@dataclass(frozen=True)
class ForestCLIPOpticalSemCLIPImageConfig(ForestCLIPOpticalFinalConfig):
    """Optical image encoder defaults used by the final SemCLIP checkpoint.

    This configuration uses the RGB-NIR gate and one-channel NIR encoder for
    compatibility with the released optical SemCLIP checkpoint. The encoder is
    initialized from the Stage-1 project checkpoint, not upstream DINOv3 weights.
    """

    spectral_alpha_init: float = 0.10
    spectral_alpha_max: float = 0.60
    nir_fusion_mode: str = "legacy_gate"
    use_nir_indices: bool = False
    load_pretrained: bool = False


@dataclass(frozen=True)
class ForestCLIPOpticalSemCLIPFinalConfig:
    """Final optical text-image alignment defaults."""

    image_feature_dim: int = 768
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
class ForestCLIPOpticalRankFinalConfig:
    """Final optical rank-loss policy used by the official SemCLIP run."""

    rank_objective: str = "true_topk_coverage"
    rank_sharp_weight: float = 0.20
    rank_sharp_margin: float = 0.025
    rank_sharp_topk: int = -1
    rank_dynamic_topk_ratio: float = 0.05
    rank_dynamic_topk_min: int = 5
    rank_dynamic_topk_max: int = 10
    rank_sharp_start_epoch: int = 6
    rank_sharp_curriculum_epochs: int = 12
    rank_sharp_scopes: str = "topk"
    rank_sharp_scope_weights: str = "1.0"
    rank_adaptive_hardness: bool = True
    rank_loss_transform: str = "log1p"
    rank_loss_transform_tau: float = 0.10


class ForestCLIPOpticalSemCLIPFinal(ForestOpticalSemCLIP):
    """ForestCLIP optical SemCLIP final version."""

    official_name = "ForestCLIP-Optical"
    final_checkpoint = FINAL_OPTICAL_SEMCLIP_CHECKPOINT
    rank_policy = ForestCLIPOpticalRankFinalConfig()

    def __init__(
        self,
        image_encoder: ForestOpticalDINOv3NIR | None = None,
        image_config: ForestCLIPOpticalSemCLIPImageConfig | None = None,
        config: ForestCLIPOpticalSemCLIPFinalConfig | None = None,
        **overrides: Any,
    ) -> None:
        image_kwargs = (image_config or ForestCLIPOpticalSemCLIPImageConfig()).to_kwargs()
        model = image_encoder or ForestOpticalDINOv3NIR(**image_kwargs)
        kwargs = (config or ForestCLIPOpticalSemCLIPFinalConfig()).to_kwargs()
        kwargs.update(overrides)
        super().__init__(image_encoder=model, **kwargs)


def build_forestclip_optical_semclip_final(**overrides: Any) -> ForestCLIPOpticalSemCLIPFinal:
    """Build final optical SemCLIP model."""

    return ForestCLIPOpticalSemCLIPFinal(**overrides)


__all__ = [
    "FINAL_OPTICAL_SEMCLIP_CHECKPOINT",
    "ForestCLIPOpticalRankFinalConfig",
    "ForestCLIPOpticalSemCLIPFinal",
    "ForestCLIPOpticalSemCLIPFinalConfig",
    "ForestCLIPOpticalSemCLIPImageConfig",
    "build_forestclip_optical_semclip_final",
]
