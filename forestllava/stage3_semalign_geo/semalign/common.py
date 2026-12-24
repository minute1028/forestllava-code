"""Shared SemCLIP building blocks.

This module keeps common text/geo/projector/loss symbols in one import
location while preserving the historical implementation in
``single_modal_semclip.py``.  It is intentionally thin so current managed
runs that still import the old class keep identical behavior.
"""

from __future__ import annotations

from forestllava.stage3_semalign_geo.semalign.single_modal import GGTTextGeoContextEncoder, ImageGeoResidualFusion, MSISemanticLateInteraction, MultiPositiveInfoNCELoss, ProjectionHead

__all__ = [
    "GGTTextGeoContextEncoder",
    "ImageGeoResidualFusion",
    "MSISemanticLateInteraction",
    "MultiPositiveInfoNCELoss",
    "ProjectionHead",
]
