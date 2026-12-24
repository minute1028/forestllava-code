"""ForestCLIP V26: score-guided OCMRF feature fusion.

V26 keeps V25's balanced multi-level native-token feature-fusion backbone, but
adds a weak score-prior bias to the reliability gate.  The prior is built
from frozen single-modal evidence:

  - Stage A classification probe: pure-classification O/M/S logits.
  - Stage B CLIP route: formal single-modal SemCLIP retrieval logits.

The prior only changes gate logits and optional weak distillation.  Final
predictions still come from the fused feature, not from score-level fusion.
"""

from __future__ import annotations

from forestllava.stage2_fusion.model.fusion.ocmrf import (
    ForestCLIPOCMRF,
    score_prior_from_logits,
)


class ForestCLIPScoreGuidedOCMRF(ForestCLIPOCMRF):
    """V25 OCMRF with score-guided reliability prior enabled by default."""

    official_name = "ForestCLIP-OCMRF-V26-ScoreGuided"

    def __init__(
        self,
        *args,
        score_guidance_enabled: bool = True,
        score_guidance_strength: float = 0.32,
        score_guidance_floor: float = 0.04,
        **kwargs,
    ):
        super().__init__(
            *args,
            score_guidance_enabled=score_guidance_enabled,
            score_guidance_strength=score_guidance_strength,
            score_guidance_floor=score_guidance_floor,
            **kwargs,
        )


__all__ = ["ForestCLIPScoreGuidedOCMRF", "score_prior_from_logits"]
