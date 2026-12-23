"""ForestCLIP Optical Encoder Module."""

from forest_clip.model.optical.forestclip_optical_final import (
    FINAL_OPTICAL_CLASSIFIER_CHECKPOINT,
    ForestCLIPOpticalFinal,
    ForestCLIPOpticalFinalConfig,
    build_forestclip_optical_final,
)
from forest_clip.model.optical.optical_clip_adapter_v7 import ForestOpticalCLIPAdapterV7
from forest_clip.model.optical.optical_convnext_nir_encoder import ForestOpticalConvNeXtNIR
from forest_clip.model.optical.optical_dinov3_nir_encoder import ForestOpticalDINOv3NIR

__all__ = [
    "FINAL_OPTICAL_CLASSIFIER_CHECKPOINT",
    "ForestCLIPOpticalFinal",
    "ForestCLIPOpticalFinalConfig",
    "ForestOpticalCLIPAdapterV7",
    "ForestOpticalConvNeXtNIR",
    "ForestOpticalDINOv3NIR",
    "build_forestclip_optical_final",
]
