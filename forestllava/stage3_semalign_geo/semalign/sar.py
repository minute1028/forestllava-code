"""SAR SemCLIP wrapper.

The SAR path currently reuses the historical single-modal SemCLIP wrapper.
This module separates the import boundary so SAR-specific CLIP logic can be
added without touching optical/MSI wrappers.
"""

from __future__ import annotations

from forestllava.stage3_semalign_geo.semalign.single_modal import ForestSingleModalSemCLIP


class ForestSARSemCLIP(ForestSingleModalSemCLIP):
    """SAR-specialized import boundary for the existing SemCLIP wrapper."""


__all__ = ["ForestSARSemCLIP"]
