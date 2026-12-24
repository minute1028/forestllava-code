"""ForestCLIP Optical Encoder Module."""

from forestllava.stage1_single_modal.optical.final_model import (
    FINAL_OPTICAL_CLASSIFIER_CHECKPOINT,
    ForestCLIPOpticalFinal,
    ForestCLIPOpticalFinalConfig,
    build_forestclip_optical_final,
)
from forestllava.stage1_single_modal.optical.clip_adapter import ForestOpticalCLIPAdapter
from forestllava.stage1_single_modal.optical.convnext_nir_encoder import ForestOpticalConvNeXtNIR
from forestllava.stage1_single_modal.optical.dinov3_nir_encoder import ForestOpticalDINOv3NIR

__all__ = [
    "FINAL_OPTICAL_CLASSIFIER_CHECKPOINT",
    "ForestCLIPOpticalFinal",
    "ForestCLIPOpticalFinalConfig",
    "ForestOpticalCLIPAdapter",
    "ForestOpticalConvNeXtNIR",
    "ForestOpticalDINOv3NIR",
    "build_forestclip_optical_final",
]
