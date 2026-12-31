"""Optical SemCLIP wrapper.

The optical path currently reuses the historical single-modal SemCLIP wrapper.
Keeping this alias in a separate module gives optical its own import boundary
before deeper refactors, without changing checkpoint keys or runtime behavior.
"""

from __future__ import annotations

from forestllava.stage3_semalign_geo.semalign.single_modal import ForestSingleModalSemCLIP


class ForestOpticalSemCLIP(ForestSingleModalSemCLIP):
    """Optical-specialized import boundary for the existing SemCLIP wrapper."""


__all__ = ["ForestOpticalSemCLIP"]
