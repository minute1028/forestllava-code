"""Feature- and score-level fusion models used by Forest-LLaVA."""

from forest_clip.model.fusion.score_evidence_v16 import (
    EvidenceMoEV16,
    FixedWeightedLogitV16,
    ScoreEvidenceRouterV16,
    WeightedLogitV16,
)
from forest_clip.model.fusion.visual_ocmrf_v25 import ForestCLIPOCMRFV25
from forest_clip.model.fusion.visual_ocmrf_v26 import ForestCLIPOCMRFV26

__all__ = [
    "EvidenceMoEV16",
    "FixedWeightedLogitV16",
    "ForestCLIPOCMRFV25",
    "ForestCLIPOCMRFV26",
    "ScoreEvidenceRouterV16",
    "WeightedLogitV16",
]
