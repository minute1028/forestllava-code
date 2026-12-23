"""Hierarchical classification heads for the four taxonomy levels."""

import torch
import torch.nn as nn


class HierarchyHeads(nn.Module):
    """Apply a LayerNorm and linear classifier at each taxonomy level."""

    def __init__(
        self,
        feature_dim: int = 512,
        num_level0: int = 4,
        num_family: int = 25,
        num_genus: int = 30,
        num_species: int = 50,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        self.heads = nn.ModuleDict({
            "level0": nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, num_level0)),
            "family": nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, num_family)),
            "genus": nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, num_genus)),
            "species": nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, num_species)),
        })

        self._init_weights()

    def _init_weights(self):
        for head in self.heads.values():
            for m in head:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x: [B, feature_dim]
        Returns:
            {"level0": [B, num_level0], "family": [B, num_family], ...}
        """
        return {name: head(x) for name, head in self.heads.items()}


def build_label_mappings(dataset_text_queries: list) -> dict:
    """Build text-to-index mappings for the four taxonomy levels from training queries."""
    mappings = {"level0": {}, "family": {}, "genus": {}, "species": {}}
    for text in dataset_text_queries:
        for level in mappings:
            name = text[level]
            if name not in mappings[level]:
                mappings[level][name] = len(mappings[level])
    return mappings


def text_to_labels(
    text_data: list,
    mappings: dict,
) -> dict:
    """Convert a batch of taxonomy text fields into integer class indices."""
    batch_size = len(text_data)
    labels = {level: torch.zeros(batch_size, dtype=torch.long) for level in mappings}
    for i, item in enumerate(text_data):
        for level in mappings:
            labels[level][i] = mappings[level].get(item[level], 0)
    return labels
