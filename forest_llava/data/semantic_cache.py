"""Schema and readers for semantic evidence caches used by Forest-LLaVA.

The cache stores frozen front-end outputs consumed by language-model training and evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import torch
import torch.nn.functional as F

# Required top-level fields. geo_group_tokens is an optional analysis input.
REQUIRED_FIELDS = {
    "sample_ids",
    "available_modalities",
    "visual_semantic_features",
    "geo_semantic_features",
    "fused_semantic_features",
    "geo_acceptance",
    "visual_logits",
    "geo_logits",
    "fused_logits",
    "species_labels",
    "text_prototypes",
    "species_index",
    "hierarchy_maps",
    "metadata",
}
OPTIONAL_FIELDS = {"geo_group_tokens", "geo_valid_ratio"}

NUM_SPECIES = 50
FEATURE_DIM = 512
FINAL_FRONTEND_VERSION = "semantic_residual_v1"
FINAL_FRONTEND_RUN = "FORESTFUSION-SEMALIGN-GEO-MAINLINE-SEED42"
FINAL_TEST_R1 = 26.69743001461029
FINAL_TEST_R5 = 61.964404582977295


def prototype_fingerprint(text_prototypes: torch.Tensor, species_index: Mapping[str, int]) -> str:
    """Fingerprint prototype tensors and class ordering for consistency checks."""
    proto = F.normalize(text_prototypes.float(), dim=-1)
    hasher = hashlib.sha256()
    hasher.update(proto.round(decimals=4).cpu().numpy().tobytes())
    order = [name for name, _ in sorted(species_index.items(), key=lambda kv: kv[1])]
    hasher.update("\u0001".join(order).encode("utf-8"))
    return hasher.hexdigest()


def _retrieval_topk(logits: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    pred = logits.topk(min(k, logits.size(1)), dim=-1).indices
    return 100.0 * float(pred.eq(labels[:, None]).any(dim=-1).float().mean())


@dataclass
class SemanticEvidenceCache:
    """Typed representation of one split in the semantic evidence cache."""

    path: str
    data: Dict[str, object]

    @classmethod
    def load(cls, path: str) -> "SemanticEvidenceCache":
        data = torch.load(path, map_location="cpu", weights_only=False)
        missing = REQUIRED_FIELDS - set(data)
        if missing:
            raise RuntimeError(f"Semantic cache {path} misses fields: {sorted(missing)}")
        cache = cls(str(path), data)
        cache._validate_shapes()
        return cache

    def __len__(self) -> int:
        return len(self.data["sample_ids"])

    def _validate_shapes(self) -> None:
        n = len(self)
        for key in ("visual_semantic_features", "geo_semantic_features", "fused_semantic_features"):
            tensor = self.data[key]
            if tensor.shape != (n, FEATURE_DIM):
                raise RuntimeError(f"{key} must be [{n},{FEATURE_DIM}], got {tuple(tensor.shape)}")
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"{key} contains non-finite values")
            norm = tensor.float().norm(dim=-1)
            if float((norm - 1.0).abs().max()) > 1e-2:
                raise RuntimeError(f"{key} is not L2-normalized (max |norm-1|={float((norm-1).abs().max()):.4f})")
        for key in ("visual_logits", "geo_logits", "fused_logits"):
            if self.data[key].shape != (n, NUM_SPECIES):
                raise RuntimeError(f"{key} must be [{n},{NUM_SPECIES}]")
        if len(self.data["available_modalities"]) != n:
            raise RuntimeError("available_modalities length mismatch")
        if len(self.data["species_labels"]) != n:
            raise RuntimeError("species_labels length mismatch")
        labels = self.data["species_labels"].long()
        if labels.shape != (n,) or bool(labels.lt(0).any()) or bool(labels.ge(NUM_SPECIES).any()):
            raise RuntimeError(f"species_labels must be [{n}] with values in [0,{NUM_SPECIES - 1}]")
        if len(set(map(str, self.data["sample_ids"]))) != n:
            raise RuntimeError("duplicate sample_ids in cache")
        proto = self.data["text_prototypes"]
        if proto.shape != (NUM_SPECIES, FEATURE_DIM):
            raise RuntimeError(f"text_prototypes must be [{NUM_SPECIES},{FEATURE_DIM}]")
        index = self.data["species_index"]
        if not isinstance(index, Mapping) or len(index) != NUM_SPECIES:
            raise RuntimeError(f"species_index must contain exactly {NUM_SPECIES} classes")
        if sorted(map(int, index.values())) != list(range(NUM_SPECIES)):
            raise RuntimeError("species_index values must be a permutation of [0,49]")
        metadata = self.data["metadata"]
        if not isinstance(metadata, Mapping) or metadata.get("image_side_geo") is not False:
            raise RuntimeError("Semantic cache must explicitly declare image_side_geo=false")
        if metadata.get("feature_dim") != FEATURE_DIM or metadata.get("normalization") != "l2":
            raise RuntimeError("Semantic cache metadata must declare feature_dim=512 and normalization=l2")
        declared_fingerprint = metadata.get("prototype_order_fingerprint")
        if declared_fingerprint and declared_fingerprint != self.fingerprint():
            raise RuntimeError("Semantic cache prototype_order_fingerprint does not match its tensors/index")

    # Accessors.
    @property
    def text_prototypes(self) -> torch.Tensor:
        return F.normalize(self.data["text_prototypes"].float(), dim=-1)

    @property
    def species_index(self) -> Mapping[str, int]:
        return self.data["species_index"]

    @property
    def hierarchy_maps(self) -> Mapping[str, torch.Tensor]:
        return self.data["hierarchy_maps"]

    @property
    def metadata(self) -> Mapping[str, object]:
        return self.data["metadata"]

    def fingerprint(self) -> str:
        return prototype_fingerprint(self.data["text_prototypes"], self.species_index)

    def geo_reliability(self) -> torch.Tensor:
        """Return Geo reliability from geo_acceptance with values in [0, 1]."""
        return self.data["geo_acceptance"].reshape(len(self), 1).float()

    def assert_final_semantic_fusion_contract(self) -> None:
        """Fail closed unless this cache was exported from the finalized v1 front end."""
        metadata = self.metadata
        expected = {
            "llm_main_feature": "fused_semantic_features",
            "llm_geo_feature": "geo_semantic_features",
            "candidate_logits": "fused_logits",
            "frontend_version": FINAL_FRONTEND_VERSION,
            "frontend_run": FINAL_FRONTEND_RUN,
        }
        mismatches = {key: (metadata.get(key), value) for key, value in expected.items() if metadata.get(key) != value}
        if mismatches:
            raise RuntimeError(f"Semantic cache is not the finalized FusionCLIP+Geo v1 contract: {mismatches}")

    def geo_available(self) -> torch.Tensor:
        """Determine Geo availability from valid-data ratio, falling back to acceptance when needed."""
        if "geo_valid_ratio" in self.data:
            return self.data["geo_valid_ratio"].reshape(len(self)).float().gt(0)
        return self.data["geo_acceptance"].reshape(len(self)).float().gt(0)

    def recompute_retrieval(self) -> Dict[str, float]:
        labels = self.data["species_labels"].long()
        out = {}
        for name in ("visual", "geo", "fused"):
            logits = self.data[f"{name}_logits"].float()
            out[f"{name}_top1"] = _retrieval_topk(logits, labels, 1)
            out[f"{name}_top5"] = _retrieval_topk(logits, labels, 5)
            out[f"{name}_top10"] = _retrieval_topk(logits, labels, 10)
        return out


def audit_single_cache(
    cache: SemanticEvidenceCache,
    expected_samples: int,
    metrics_json: Optional[str] = None,
    tolerance_pp: float = 0.05,
) -> Dict[str, object]:
    """Validate one split cache and return a summary; raise an error for invalid data."""
    report: Dict[str, object] = {"path": cache.path, "samples": len(cache)}
    if len(cache) != expected_samples:
        raise RuntimeError(f"{cache.path}: expected {expected_samples} samples, got {len(cache)}")

    recomputed = cache.recompute_retrieval()
    report["recomputed_retrieval"] = recomputed
    report["fingerprint"] = cache.fingerprint()

    if metrics_json is not None:
        metrics = json.loads(Path(metrics_json).read_text(encoding="utf-8"))
        test_metrics = metrics.get("test_metrics", metrics)
        compared = 0
        for name in ("visual", "fused"):
            block = test_metrics.get(name, {}).get("species") if isinstance(test_metrics.get(name), Mapping) else None
            if not isinstance(block, Mapping):
                raise RuntimeError(
                    f"{metrics_json}: missing required test_metrics.{name}.species Top-1/Top-5 block"
                )
            for k in ("top1", "top5"):
                if k not in block:
                    raise RuntimeError(f"{metrics_json}: missing {name}.species.{k}")
                official = float(block[k])
                mine = recomputed[f"{name}_{k}"]
                if abs(official - mine) > tolerance_pp:
                    raise RuntimeError(
                        f"{cache.path}: {name} {k} mismatch cache={mine:.4f} vs metrics={official:.4f}"
                        f" (> {tolerance_pp}pp)"
                    )
                compared += 1
        if compared != 4:
            raise RuntimeError(f"{metrics_json}: expected four visual/fused retrieval comparisons, got {compared}")
        report["metrics_consistency"] = "ok"
    return report


def audit_split_disjointness(caches: Mapping[str, SemanticEvidenceCache]) -> None:
    """Check that split IDs are disjoint and prototype fingerprints match."""
    id_sets = {split: set(map(str, cache.data["sample_ids"])) for split, cache in caches.items()}
    splits = list(id_sets)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            overlap = id_sets[splits[i]] & id_sets[splits[j]]
            if overlap:
                raise RuntimeError(f"sample_id overlap between {splits[i]} and {splits[j]}: {list(overlap)[:5]}")
    fingerprints = {split: cache.fingerprint() for split, cache in caches.items()}
    if len(set(fingerprints.values())) != 1:
        raise RuntimeError(f"prototype fingerprints differ across splits: {fingerprints}")
