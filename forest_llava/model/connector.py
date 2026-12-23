"""Map fused visual and geographic semantic features to language-model evidence tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn as nn


# Type-embedding indices for the main and Geo tokens.
TYPE_FUSED = 0
TYPE_GEO = 1
TYPE_NO_GEO = 2
NUM_TYPES = 3


@dataclass
class SemanticSource:
    """Describe the semantic evidence sources available in one batch."""

    semantic_source: Sequence[str]  # Each sample uses the fused semantic source in the final configuration.
    geo_available: torch.Tensor      # BoolTensor[B]


def _build_projector(
    semantic_dim: int, projector_hidden: int, llm_hidden: int, dropout: float
) -> nn.Sequential:
    """Bottleneck projector: LN -> semantic bottleneck -> LLM embedding."""
    return nn.Sequential(
        nn.LayerNorm(semantic_dim),
        nn.Linear(semantic_dim, projector_hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(projector_hidden, llm_hidden),
    )


class SemanticEvidenceConnector(nn.Module):
    """Project fused and Geo features into two language-model evidence tokens."""

    def __init__(
        self,
        semantic_dim: int = 512,
        llm_hidden: int = 4096,
        dropout: float = 0.0,
        projector_hidden: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.semantic_dim = int(semantic_dim)
        self.llm_hidden = int(llm_hidden)
        self.projector_hidden = int(projector_hidden or min(self.llm_hidden, 1024))
        self.fused_projector = _build_projector(
            self.semantic_dim, self.projector_hidden, self.llm_hidden, dropout
        )
        self.geo_projector = _build_projector(
            self.semantic_dim, self.projector_hidden, self.llm_hidden, dropout
        )
        # Fused, Geo, and no-Geo type embeddings; no-Geo replaces the full token when Geo is unavailable.
        self.type_embedding = nn.Embedding(NUM_TYPES, self.llm_hidden)
        nn.init.normal_(self.type_embedding.weight, std=0.02)

    def _main_type_index(self, semantic_source: Sequence[str], device: torch.device) -> torch.Tensor:
        invalid = [str(source) for source in semantic_source if str(source) != "fused"]
        if invalid:
            raise ValueError(f"Final Forest-LLaVA only accepts semantic_source='fused', got {invalid[:3]}")
        return torch.full((len(semantic_source),), TYPE_FUSED, dtype=torch.long, device=device)

    def forward(
        self,
        semantic_feature: torch.Tensor,
        geo_semantic_feature: torch.Tensor,
        geo_reliability: torch.Tensor,
        semantic_source: Sequence[str],
        geo_available: torch.Tensor,
    ) -> torch.Tensor:
        if semantic_feature.dim() != 2 or semantic_feature.size(-1) != self.semantic_dim:
            raise ValueError(f"semantic_feature must be [B,{self.semantic_dim}], got {tuple(semantic_feature.shape)}")
        if geo_semantic_feature.shape != semantic_feature.shape:
            raise ValueError("geo_semantic_feature must match semantic_feature shape")
        batch = semantic_feature.size(0)
        device = semantic_feature.device
        dtype = self.type_embedding.weight.dtype

        semantic_feature = semantic_feature.to(dtype)
        geo_semantic_feature = geo_semantic_feature.to(dtype)
        geo_reliability = geo_reliability.reshape(batch, 1).to(dtype)
        geo_available = geo_available.reshape(batch).bool().to(device)

        # Main token.
        main_type = self._main_type_index(semantic_source, device)
        main_token = self.fused_projector(semantic_feature) + self.type_embedding(main_type)

        # Geo token; a learned no-Geo type embedding replaces it when Geo is unavailable.
        geo_projected = self.geo_projector(geo_semantic_feature)
        # Reliability is validated and retained for audit, but does not scale the
        # independent Geo token because it already gates the fused front-end token.
        if bool((geo_reliability < 0).any()) or bool((geo_reliability > 1).any()):
            raise ValueError("geo_reliability must be in [0,1]")
        geo_present_token = geo_projected + self.type_embedding(
            torch.full((batch,), TYPE_GEO, dtype=torch.long, device=device)
        )
        no_geo_token = self.type_embedding(
            torch.full((batch,), TYPE_NO_GEO, dtype=torch.long, device=device)
        )
        geo_token = torch.where(geo_available.unsqueeze(-1), geo_present_token, no_geo_token)

        evidence_tokens = torch.stack([main_token, geo_token], dim=1)  # [B, 2, H]
        return evidence_tokens

    @property
    def num_evidence_tokens(self) -> int:
        return 2
