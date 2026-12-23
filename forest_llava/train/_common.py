"""Shared configuration, model construction, data loading, and run-manifest utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import random
from pathlib import Path
from typing import Dict, Mapping

import yaml

from forest_llava.data.instruction_dataset import ForestLLaVACollator, ForestLLaVAInstructionDataset  # noqa: E402
from forest_llava.data.semantic_cache import SemanticEvidenceCache, audit_single_cache  # noqa: E402


def load_config(path: str) -> Dict[str, object]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    # Allow a launcher to override empty cache paths with Stage 3 exports through environment variables.
    env_overrides = {
        "train_cache": os.environ.get("FORESTLLAVA_TRAIN_CACHE"),
        "val_cache": os.environ.get("FORESTLLAVA_VAL_CACHE"),
        "test_cache": os.environ.get("FORESTLLAVA_TEST_CACHE"),
        "geo_checkpoint": os.environ.get("FORESTLLAVA_GEO_CHECKPOINT"),
        "output_experiment_dir": os.environ.get("FORESTLLAVA_EXPERIMENT_DIR"),
        "output_checkpoint_dir": os.environ.get("FORESTLLAVA_CHECKPOINT_DIR"),
    }
    for key, value in env_overrides.items():
        if value:
            config[key] = value
    return config


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_and_tokenizer(config: Mapping[str, object]):
    """Build Forest-LLaVA and its tokenizer for training."""
    from forest_llava.model.forestllava_model import build_forestllava  # noqa: WPS433

    return build_forestllava(dict(config))


def build_dataset(instruction_path: str, cache_path: str, top_k: int) -> ForestLLaVAInstructionDataset:
    cache = SemanticEvidenceCache.load(cache_path)
    return ForestLLaVAInstructionDataset(instruction_path, cache, top_k=top_k)


def build_preserve_recover_sampler(dataset, seed: int):
    """Balance frontend-preservation (Choice 1) and recoverable (Choice 2-10) samples."""
    import torch
    from torch.utils.data import WeightedRandomSampler

    groups = []
    for record in dataset.records:
        first_line = record.assistant_target.splitlines()[0] if record.assistant_target else ""
        try:
            rank = int(first_line.split(":", 1)[1].strip()) if first_line.startswith("Choice:") else -1
        except (IndexError, ValueError):
            rank = -1
        if rank < 1:
            raise RuntimeError("Balanced rerank training requires constrained targets with Choice: 1..K")
        groups.append(0 if rank == 1 else 1)
    counts = torch.bincount(torch.tensor(groups), minlength=2).float()
    if bool((counts == 0).any()):
        raise RuntimeError(f"Preserve/recover sampler requires both groups, got counts={counts.tolist()}")
    weights = torch.tensor([1.0 / counts[group] for group in groups], dtype=torch.double)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=generator)


def stratified_validation_subset(dataset, cache: SemanticEvidenceCache, max_samples: int, seed: int):
    """Select a fixed class-stratified validation subset without changing model inputs."""
    import numpy as np
    from torch.utils.data import Subset

    if max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    labels = cache.data["species_labels"].long()
    cache_rows = {str(sample_id): row for row, sample_id in enumerate(cache.data["sample_ids"])}
    by_class: Dict[int, list[int]] = {}
    for dataset_index, record in enumerate(dataset.records):
        row = cache_rows.get(str(record.sample_id))
        if row is None:
            raise RuntimeError(f"Validation query sample_id missing from cache: {record.sample_id}")
        by_class.setdefault(int(labels[row]), []).append(dataset_index)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    per_class = max(1, max_samples // max(len(by_class), 1))
    for class_index in sorted(by_class):
        indices = np.asarray(by_class[class_index], dtype=np.int64)
        rng.shuffle(indices)
        chosen.extend(indices[:per_class].tolist())
    if len(chosen) < max_samples:
        remaining = np.asarray(sorted(set(range(len(dataset))) - set(chosen)), dtype=np.int64)
        rng.shuffle(remaining)
        chosen.extend(remaining[: max_samples - len(chosen)].tolist())
    return Subset(dataset, sorted(chosen[:max_samples]))


def _token_f1(prediction: str, reference: str) -> float:
    import re
    from collections import Counter

    pred = Counter(re.findall(r"[a-z0-9]+", prediction.lower()))
    ref = Counter(re.findall(r"[a-z0-9]+", reference.lower()))
    overlap = sum((pred & ref).values())
    precision = overlap / max(sum(pred.values()), 1)
    recall = overlap / max(sum(ref.values()), 1)
    return 200.0 * precision * recall / max(precision + recall, 1e-12)


def validation_rerank_metrics(predictions, dataset, cache: SemanticEvidenceCache) -> Dict[str, float]:
    """Compute label-free-generation selection metrics on a fixed Validation subset."""
    from forest_llava.eval.eval_forestllava import (  # noqa: WPS433
        RerankSample,
        compute_reranking_metrics,
        species_name_to_index,
    )

    by_id = {str(record["sample_id"]): record for record in predictions}
    if len(by_id) != len(dataset):
        raise RuntimeError("Validation generation did not return exactly one prediction per selected sample")
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        expected_ids = {
            str(dataset.dataset.records[index].sample_id)  # type: ignore[attr-defined]
            for index in dataset.indices  # type: ignore[attr-defined]
        }
    else:
        expected_ids = {str(record.sample_id) for record in dataset.records}
    if set(by_id) != expected_ids:
        raise RuntimeError(
            f"Validation prediction ID mismatch: missing={len(expected_ids - set(by_id))}, "
            f"unexpected={len(set(by_id) - expected_ids)}"
        )
    cache_rows = {str(sample_id): row for row, sample_id in enumerate(cache.data["sample_ids"])}
    if not set(by_id).issubset(cache_rows):
        raise RuntimeError("Validation generation returned sample IDs outside the Validation cache")
    logits = cache.data["fused_logits"].float()
    rows = []
    for sample_id, prediction in by_id.items():
        row = cache_rows[sample_id]
        topk = logits[row].topk(min(10, logits.size(1))).indices.tolist()
        parsed_choice = str(prediction["parsed"].get("Choice", "")).strip()
        try:
            rank = int(parsed_choice)
        except ValueError:
            rank = -1
        choice = topk[rank - 1] if 1 <= rank <= len(topk) else -1
        rows.append(RerankSample(
            gt=int(cache.data["species_labels"][row]),
            frontend_topk=topk,
            llm_choice=choice,
        ))
    rerank = compute_reranking_metrics(rows, top_k=10)
    parsed = [by_id[sample_id].get("parsed", {}) for sample_id in by_id]
    required = (
        "Choice", "Species", "Genus", "Family", "Life form", "Frontend score",
        "Frontend benchmark", "Confidence", "Image description", "Species knowledge",
    )
    rerank["complete_response_rate"] = 100.0 * sum(
        all(str(item.get(field, "")).strip() for field in required) for item in parsed
    ) / max(len(parsed), 1)
    rerank["image_description_present_rate"] = 100.0 * sum(
        bool(str(item.get("Image description", "")).strip()) for item in parsed
    ) / max(len(parsed), 1)
    rerank["species_knowledge_present_rate"] = 100.0 * sum(
        bool(str(item.get("Species knowledge", "")).strip()) for item in parsed
    ) / max(len(parsed), 1)
    records = dataset.dataset.records if hasattr(dataset, "dataset") else dataset.records
    references = {
        str(record.sample_id): str(record.evaluation_image_description).strip()
        for record in records
        if str(record.evaluation_image_description).strip()
    }
    if references:
        if not set(by_id).issubset(references):
            raise RuntimeError("Validation scene references do not cover every generated sample")
        rerank["image_description_reference_token_f1"] = sum(
            _token_f1(
                str(by_id[sample_id].get("parsed", {}).get("Image description", "")),
                references[sample_id],
            )
            for sample_id in by_id
        ) / max(len(by_id), 1)
    return rerank


def passes_preservation_gate(
    metrics: Mapping[str, float], minimum_net_gain_pp: float, maximum_damage_rate: float,
    minimum_complete_response_rate: float = 95.0,
    minimum_description_reference_f1: float = 40.0,
) -> bool:
    """Require complete descriptions while preserving frozen frontend recognition accuracy."""
    return (
        float(metrics["net_gain"]) >= float(minimum_net_gain_pp)
        and float(metrics["damage_rate"]) <= float(maximum_damage_rate)
        and float(metrics.get("complete_response_rate", 0.0)) >= float(minimum_complete_response_rate)
        and float(metrics.get("image_description_present_rate", 0.0)) >= float(minimum_complete_response_rate)
        and float(metrics.get("species_knowledge_present_rate", 0.0)) >= float(minimum_complete_response_rate)
        and float(metrics.get("image_description_reference_token_f1", 0.0)) >= float(minimum_description_reference_f1)
    )


def rerank_selection_key(metrics: Mapping[str, float], val_loss: float) -> tuple[float, ...]:
    """Select complete grounded answers first, then recognition preservation and reranking."""
    return (
        float(metrics.get("complete_response_rate", 0.0)),
        float(metrics.get("image_description_present_rate", 0.0)),
        float(metrics.get("species_knowledge_present_rate", 0.0)),
        float(metrics.get("image_description_reference_token_f1", 0.0)),
        float(metrics["llm_reranked_top1"]),
        float(metrics["net_gain"]),
        -float(metrics["damage_rate"]),
        -float(val_loss),
    )


def connector_rerank_declined(
    previous_rerank: float | None, current_rerank: float, tolerance_pp: float = 0.0
) -> bool:
    """Stop only after a strict epoch-to-epoch Validation reranking decline."""
    return (
        previous_rerank is not None
        and float(current_rerank) < float(previous_rerank) - max(float(tolerance_pp), 0.0)
    )


def select_final_llm_stage(warmup_score: float, lora_score: float | None, lora_eligible: bool) -> str:
    """Only a gated full-answer LoRA can be a publishable final Forest-LLaVA model."""
    del warmup_score
    if lora_eligible and lora_score is not None:
        return "instruction_lora"
    return "rejected"


def file_hash(path: str) -> str:
    if not path or not Path(path).exists():
        return ""
    hasher = hashlib.sha256()
    hasher.update(Path(path).read_bytes())
    return hasher.hexdigest()[:16]


def write_run_manifest(run_dir: Path, config: Mapping[str, object], extra: Mapping[str, object]) -> None:
    lora_config = dict(config.get("instruction_lora", {}) or {})
    manifest = {
        "geo_checkpoint": config.get("geo_checkpoint"),
        "semantic_cache": {
            "train": config.get("train_cache"),
            "val": config.get("val_cache"),
            "test": config.get("test_cache"),
        },
        "llm_base": config.get("llm_base"),
        "remote_sensing_adapter_init": config.get("remote_sensing_adapter_init"),
        "lora": {
            key: lora_config.get(key)
            for key in ("lora_r", "lora_alpha", "lora_dropout", "lora_target_modules")
        },
        "top_k": config.get("top_k"),
        "max_length": config.get("max_length"),
        "seed": config.get("seed"),
        "decoding": config.get("decoding", {}),
        **dict(extra),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def snapshot_run_config(run_dir: Path, config_path: str, config: Mapping[str, object]) -> None:
    """Save both the submitted and environment-resolved configurations."""
    shutil.copy2(config_path, run_dir / "submitted_config.yaml")
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def build_cosine_scheduler(optimizer, loader_steps: int, epochs: int, grad_accum_steps: int, warmup_ratio: float):
    """Cosine schedule over optimizer updates, including gradient accumulation."""
    from torch.optim.lr_scheduler import LambdaLR

    updates_per_epoch = max(1, math.ceil(loader_steps / max(grad_accum_steps, 1)))
    total_updates = max(1, updates_per_epoch * epochs)
    warmup_updates = int(total_updates * max(0.0, min(float(warmup_ratio), 1.0)))

    def lr_lambda(step: int) -> float:
        if warmup_updates and step < warmup_updates:
            return float(step + 1) / float(warmup_updates)
        progress = (step - warmup_updates) / max(total_updates - warmup_updates, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    return LambdaLR(optimizer, lr_lambda), total_updates


def write_training_summary(
    run_dir: Path,
    stage: str,
    best_selection_loss: float,
    history,
    trainable_parameters: int,
    loss_label: str = "Best validation loss",
) -> None:
    lines = [
        f"# Forest-LLaVA {stage}",
        "",
        f"- {loss_label}: {best_selection_loss:.6f}",
        f"- Trainable parameters: {trainable_parameters:,}",
        f"- Completed epochs: {len(history)}",
        "- Checkpoint selection is recorded in run_manifest.json and metrics.json.",
        "- Test split was not used for checkpoint selection.",
    ]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def move_batch(batch: Dict[str, object], device) -> Dict[str, object]:
    import torch

    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return out
