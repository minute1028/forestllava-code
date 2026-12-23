"""Safe class prototype bank for ForestCLIP text/taxonomy alignment.

The bank stores one frozen prototype matrix per hierarchy level.  It is built
from class names, not from the current sample text, so it can be used in
classification without label leakage.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Dict, Iterable, List, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_LEVELS = ["level0", "family", "genus", "species"]


def taxonomy_prompt(level: str, values: Mapping[str, str]) -> str:
    """Return a fixed text prompt for a taxonomy level."""
    species = values.get("species", "")
    genus = values.get("genus", "")
    family = values.get("family", "")
    level0 = values.get("level0", "")
    if level == "species":
        return f"A tree species of {species}, genus {genus}, family {family}, belonging to {level0}."
    if level == "genus":
        return f"A tree genus of {genus}, family {family}, belonging to {level0}."
    if level == "family":
        return f"A tree family of {family}, belonging to {level0}."
    return f"A tree vegetation category of {level0}."


def _hash_embedding(text: str, dim: int = 512) -> torch.Tensor:
    """Deterministic fallback embedding for smoke tests without loading a text tower."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    vals = []
    seed = digest
    while len(vals) < dim:
        seed = hashlib.sha256(seed).digest()
        vals.extend([(b / 127.5) - 1.0 for b in seed])
    vec = torch.tensor(vals[:dim], dtype=torch.float32)
    return F.normalize(vec, dim=0)


def build_level_prompts(
    rows: Iterable[Mapping[str, str]],
    mappings: Mapping[str, Mapping[str, int]],
) -> Dict[str, List[str]]:
    """Build prompts ordered by label index for every hierarchy level."""
    class_values: Dict[str, List[Optional[Dict[str, str]]]] = {
        level: [None] * len(mappings[level]) for level in MODEL_LEVELS
    }
    for row in rows:
        vals = {
            "level0": str(row.get("level0", "")).strip(),
            "family": str(row.get("level1_family", "")).strip(),
            "genus": str(row.get("level2_genus", "")).strip(),
            "species": str(row.get("level3_species", "")).strip(),
        }
        for level in MODEL_LEVELS:
            idx = mappings[level].get(vals[level])
            if idx is not None and class_values[level][idx] is None:
                class_values[level][idx] = dict(vals)

    prompts: Dict[str, List[str]] = {}
    for level in MODEL_LEVELS:
        inv = [None] * len(mappings[level])
        for name, idx in mappings[level].items():
            inv[idx] = name
        level_prompts = []
        for idx, name in enumerate(inv):
            vals = class_values[level][idx] or {"level0": name or "", "family": name or "", "genus": name or "", "species": name or ""}
            level_prompts.append(taxonomy_prompt(level, vals))
        prompts[level] = level_prompts
    return prompts


class ClassPrototypeBank(nn.Module):
    """Frozen hierarchy text prototypes plus learnable logit scales."""

    def __init__(
        self,
        prototypes: Mapping[str, torch.Tensor],
        prompt_meta: Optional[Mapping[str, List[str]]] = None,
        learnable_scale: bool = True,
        init_temperature: float = 0.07,
    ):
        super().__init__()
        self.prompt_meta = dict(prompt_meta or {})
        for level in MODEL_LEVELS:
            proto = F.normalize(prototypes[level].float(), dim=-1)
            self.register_buffer(f"{level}_prototypes", proto)
        init_scale = torch.tensor(1.0 / max(init_temperature, 1e-6)).log()
        self.logit_scales = nn.ParameterDict({
            level: nn.Parameter(init_scale.clone(), requires_grad=learnable_scale)
            for level in MODEL_LEVELS
        })

    @classmethod
    def from_hash_prompts(
        cls,
        prompts: Mapping[str, List[str]],
        dim: int = 512,
        **kwargs,
    ) -> "ClassPrototypeBank":
        prototypes = {
            level: torch.stack([_hash_embedding(text, dim=dim) for text in prompts[level]], dim=0)
            for level in MODEL_LEVELS
        }
        return cls(prototypes, prompt_meta=prompts, **kwargs)

    @classmethod
    @torch.no_grad()
    def from_text_encoder(
        cls,
        prompts: Mapping[str, List[str]],
        text_encoder: nn.Module,
        dim: int = 512,
        batch_size: int = 64,
        **kwargs,
    ) -> "ClassPrototypeBank":
        device = next(text_encoder.parameters()).device
        encoded: Dict[str, torch.Tensor] = {}
        for level in MODEL_LEVELS:
            chunks = []
            texts = prompts[level]
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                if hasattr(text_encoder, "_encode"):
                    feat = text_encoder._encode(batch)
                else:
                    raise TypeError("text_encoder must provide _encode(texts)")
                chunks.append(feat.detach().float().cpu())
            mat = torch.cat(chunks, dim=0)
            if mat.size(-1) != dim:
                if mat.size(-1) > dim:
                    mat = mat[:, :dim]
                else:
                    mat = F.pad(mat, (0, dim - mat.size(-1)))
            encoded[level] = mat
        return cls(encoded, prompt_meta=prompts, **kwargs).to(device)

    def logits(self, features: Mapping[str, torch.Tensor] | torch.Tensor) -> Dict[str, torch.Tensor]:
        if torch.is_tensor(features):
            features = {level: features for level in MODEL_LEVELS}
        out = {}
        for level in MODEL_LEVELS:
            feat = F.normalize(features[level], dim=-1)
            proto = F.normalize(getattr(self, f"{level}_prototypes"), dim=-1)
            scale = self.logit_scales[level].exp().clamp(1.0, 100.0)
            out[level] = scale * feat @ proto.t()
        return out

    @torch.no_grad()
    def shuffle_prototypes_(self, seed: int = 42) -> Dict[str, List[int]]:
        """Shuffle class-prototype order for leakage diagnostics."""
        permutations: Dict[str, List[int]] = {}
        for level in MODEL_LEVELS:
            proto = getattr(self, f"{level}_prototypes")
            generator = torch.Generator(device=proto.device)
            generator.manual_seed(seed + len(permutations))
            perm = torch.randperm(proto.size(0), generator=generator, device=proto.device)
            proto.copy_(proto[perm])
            permutations[level] = [int(x) for x in perm.detach().cpu().tolist()]
        return permutations

    def meta(self) -> Dict[str, object]:
        return {
            "levels": MODEL_LEVELS,
            "num_classes": {level: int(getattr(self, f"{level}_prototypes").size(0)) for level in MODEL_LEVELS},
            "prompt_template": "A tree species of {species}, genus {genus}, family {family}, belonging to {level0}.",
            "prompt_examples": {level: list(self.prompt_meta.get(level, []))[:5] for level in MODEL_LEVELS},
            "logit_scales": {level: float(self.logit_scales[level].exp().detach().cpu().clamp(1.0, 100.0)) for level in MODEL_LEVELS},
        }
