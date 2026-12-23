"""Formal direct SemCLIP weighted-logit evaluation for ForestCLIP V13.

This evaluation does not rebuild single-modal branches inside the fusion
wrapper.  It loads the official Optical/MSI/SAR SemCLIP checkpoints as full
single-modal models, computes each model's own formal retrieval logits, and
then applies fixed score-level late fusion.

The intended paper-facing interpretation is:
  O/M/S are the official single-modal SemCLIP retrieval paths;
  OMS is a training-free weighted late-fusion baseline over those logits.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from forest_clip.data.species_profiles import load_species_profiles  # noqa: E402
from forest_clip.model.text.class_prototype_bank import MODEL_LEVELS  # noqa: E402
from forest_clip.data.forest_fusion_dataset import DEFAULT_SPECIES_PROFILE  # noqa: E402
from forest_clip.data.forest_fusion_dataset import (  # noqa: E402
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    DEFAULT_TEST_CSV,
)
from forest_clip.train.fusion.formal_semclip_native import (  # noqa: E402
    build_semclip_model_from_checkpoint,
)
from forest_clip.train.semclip.train_single_modal_semclip import (  # noqa: E402
    DEFAULT_IMAGE_ROOT,
    DEFAULT_LABEL_ROOT,
    SingleModalSemCLIPDataset,
    build_context_prototypes,
    build_image_index,
    build_label_mappings,
    build_species_hierarchy_maps,
    build_text_queries,
    collate_fn,
    finalize_candidate_metrics,
    finalize_level_metrics,
    labels_from_text,
    update_species_derived_metrics,
)


DEFAULT_OPTICAL_CKPT = "artifacts/checkpoints/forestclip_semclip/seed42/optical/best_model.pth"
DEFAULT_MSI_CKPT = "artifacts/checkpoints/forestclip_semclip/seed42/msi/best_model.pth"
DEFAULT_SAR_CKPT = "artifacts/checkpoints/forestclip_semclip/seed42/sar/best_model.pth"


def _load_rows(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _ckpt_state(ckpt_path: str) -> Mapping[str, object]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Checkpoint must be a mapping: {ckpt_path}")
    return ckpt


def _official_logit_batch_size(ckpt_path: str, requested: int, fallback: int) -> int:
    """Batch size for collecting native SemCLIP logits.

    Single-modal SemCLIP uses GGT-style image-side geo fusion, whose auxiliary
    normalizer is batch-min/max based.  Therefore paper-facing native logits are
    only exactly reproducible when the logit collection batch size matches the
    original single-modal evaluation.  ``requested<=0`` means "use checkpoint
    config batch_size"; positive values are kept as an explicit diagnostic
    override.
    """
    if int(requested) > 0:
        return int(requested)
    ckpt = _ckpt_state(ckpt_path)
    config = ckpt.get("config", {}) if isinstance(ckpt, Mapping) else {}
    if isinstance(config, Mapping) and int(config.get("batch_size", 0) or 0) > 0:
        return int(config["batch_size"])
    return int(fallback)


def _build_model_from_training_config(
    modality: str,
    ckpt: Mapping[str, object],
    num_classes: Mapping[str, int],
    device: torch.device,
) -> Tuple[torch.nn.Module, argparse.Namespace]:
    """Rebuild the exact single-modal SemCLIP path from checkpoint config."""
    return build_semclip_model_from_checkpoint(modality, ckpt, num_classes, device)


def _dataset(
    modality: str,
    csv_path: str,
    input_size: int,
    species_profiles: Mapping[str, object],
    image_root: str = DEFAULT_IMAGE_ROOT,
    label_root: str = DEFAULT_LABEL_ROOT,
) -> SingleModalSemCLIPDataset:
    image_dir = str(Path(image_root) / SingleModalSemCLIPDataset.MODALITY_DIRS[modality])
    index = build_image_index(image_dir)
    return SingleModalSemCLIPDataset(
        modality=modality,
        csv_path=csv_path,
        image_root=image_root,
        label_root=label_root,
        max_samples=None,
        input_size=input_size,
        training=False,
        image_index=index,
        species_profiles=species_profiles,
    )


def _assert_same_samples(reference: List[str], current: List[str], modality: str, split: str) -> None:
    if reference != current:
        for i, (a, b) in enumerate(zip(reference, current)):
            if a != b:
                raise ValueError(
                    f"Sample order mismatch for {modality}/{split} at {i}: {a} != {b}"
                )
        if len(reference) != len(current):
            raise ValueError(
                f"Sample count mismatch for {modality}/{split}: "
                f"{len(reference)} != {len(current)}"
            )


def _new_buckets() -> Tuple[Dict[str, Dict[str, int]], Dict[str, int]]:
    level_bucket = {
        level: {"correct1": 0, "correct5": 0, "total": 0}
        for level in MODEL_LEVELS
    }
    cand_bucket = {
        "species_total": 0,
        "species_top1_correct": 0,
        "species_top5_correct": 0,
        "wrong_species_total": 0,
        "wrong_same_genus": 0,
        "wrong_same_family": 0,
        "wrong_same_level0": 0,
        "top5_contains_same_genus": 0,
        "top5_contains_same_family": 0,
        "top5_contains_same_level0": 0,
    }
    return level_bucket, cand_bucket


def _finalize_from_logits(
    logits: torch.Tensor,
    labels: Mapping[str, torch.Tensor],
    hierarchy_maps: Mapping[str, torch.Tensor],
) -> Dict[str, float]:
    level_bucket, cand_bucket = _new_buckets()
    update_species_derived_metrics(logits, labels, level_bucket, cand_bucket, hierarchy_maps)
    levels = finalize_level_metrics(level_bucket)
    candidate = finalize_candidate_metrics(cand_bucket)
    return {
        "species_top1": levels["species"]["top1"],
        "species_top5": levels["species"]["top5"],
        "genus_top1": levels["genus"]["top1"],
        "genus_top5": levels["genus"]["top5"],
        "family_top1": levels["family"]["top1"],
        "family_top5": levels["family"]["top5"],
        "level0_top1": levels["level0"]["top1"],
        "level0_top5": levels["level0"]["top5"],
        "wrong_same_genus": candidate["wrong_same_genus"],
        "wrong_same_family": candidate["wrong_same_family"],
        "wrong_same_level0": candidate["wrong_same_level0"],
        "top5_contains_same_genus": candidate["top5_contains_same_genus"],
        "top5_contains_same_family": candidate["top5_contains_same_family"],
        "top5_contains_same_level0": candidate["top5_contains_same_level0"],
    }


@torch.no_grad()
def _collect_logits(
    modality: str,
    ckpt_path: str,
    split_name: str,
    split_ds: SingleModalSemCLIPDataset,
    train_ds_for_aux: SingleModalSemCLIPDataset,
    text_queries: List[Dict[str, str]],
    mappings: Mapping[str, Mapping[str, int]],
    batch_size: int,
    num_workers: int,
    prototype_batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[str]]:
    ckpt = _ckpt_state(ckpt_path)
    num_classes = {level: len(mappings[level]) for level in MODEL_LEVELS}
    model, model_args = _build_model_from_training_config(modality, ckpt, num_classes, device)
    prototypes = build_context_prototypes(
        model,
        text_queries,
        train_ds_for_aux,
        mappings,
        device,
        batch_size=prototype_batch_size,
    )
    species_proto = prototypes["species"].to(device)
    loader = DataLoader(
        split_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    all_logits: List[torch.Tensor] = []
    labels_cpu: Dict[str, List[torch.Tensor]] = {level: [] for level in MODEL_LEVELS}
    sample_ids: List[str] = []
    for batch in tqdm(loader, desc=f"{split_name}-{modality}", leave=False):
        images = batch["images"].to(device=device, dtype=torch.float32)
        aux = batch["auxiliary_data"].to(device=device, dtype=torch.float32)
        aux_mask = batch["aux_mask"].to(device=device, dtype=torch.bool)
        image_z, encoder_out = model.encode_image_with_output(
            images,
            geo=aux if not getattr(model, "disable_image_geo_fusion", False) else None,
            geo_mask=aux_mask,
            encoder_geo=aux if getattr(model_args, "use_encoder_geo", False) else None,
            encoder_geo_mask=aux_mask if getattr(model_args, "use_encoder_geo", False) else None,
        )
        logits = model.retrieval_logits(image_z.float(), encoder_out, species_proto)
        all_logits.append(logits.detach().cpu())
        labels = labels_from_text(batch["text_data"], mappings, device)
        for level in MODEL_LEVELS:
            labels_cpu[level].append(labels[level].detach().cpu())
        sample_ids.extend(batch["sample_id"])

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        torch.cat(all_logits, dim=0),
        {level: torch.cat(parts, dim=0) for level, parts in labels_cpu.items()},
        sample_ids,
    )


def _evaluate_split(
    split_name: str,
    csv_path: str,
    train_ds_for_aux: SingleModalSemCLIPDataset,
    text_queries: List[Dict[str, str]],
    mappings: Mapping[str, Mapping[str, int]],
    hierarchy_maps: Mapping[str, torch.Tensor],
    species_profiles: Mapping[str, object],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    enabled_modalities = tuple(args.only_modalities)
    split_datasets = {
        mod: _dataset(
            mod,
            csv_path,
            args.input_size,
            species_profiles,
            image_root=args.image_root,
            label_root=args.label_root,
        )
        for mod in enabled_modalities
    }
    ref_mod = enabled_modalities[0]
    ref_ids = [str(s["sample_id"]) for s in split_datasets[ref_mod].samples]
    for mod in enabled_modalities[1:]:
        _assert_same_samples(
            ref_ids,
            [str(s["sample_id"]) for s in split_datasets[mod].samples],
            mod,
            split_name,
        )

    logits: Dict[str, torch.Tensor] = {}
    labels = None
    for mod, ckpt in [
        ("optical", args.semclip_ckpt_optical),
        ("msi", args.semclip_ckpt_msi),
        ("sar", args.semclip_ckpt_sar),
    ]:
        if mod not in enabled_modalities:
            continue
        logit_bs = _official_logit_batch_size(ckpt, args.logit_batch_size, args.batch_size)
        mod_logits, mod_labels, sample_ids = _collect_logits(
            mod,
            ckpt,
            split_name,
            split_datasets[mod],
            train_ds_for_aux,
            text_queries,
            mappings,
            logit_bs,
            args.num_workers,
            args.prototype_batch_size,
            device,
        )
        _assert_same_samples(ref_ids, sample_ids, mod, split_name)
        logits[mod] = mod_logits
        if labels is None:
            labels = mod_labels

    assert labels is not None
    hierarchy_cpu = {k: v.cpu() for k, v in hierarchy_maps.items()}
    raw_weights = torch.tensor(args.weights, dtype=torch.float32)
    norm_weights = raw_weights / raw_weights.sum().clamp_min(1e-6)
    result: Dict[str, object] = {
        "num_samples": len(ref_ids),
        "weights_raw": args.weights,
        "weights_normalized": [float(x) for x in norm_weights.tolist()],
        "only_modalities": list(enabled_modalities),
    }
    score_items: List[Tuple[str, torch.Tensor]] = []
    if "optical" in logits:
        score_items.append(("O", logits["optical"]))
    if "msi" in logits:
        score_items.append(("M", logits["msi"]))
    if "sar" in logits:
        score_items.append(("S", logits["sar"]))
    if "optical" in logits and "msi" in logits:
        score_items.append(("OM", norm_weights[0] * logits["optical"] + norm_weights[1] * logits["msi"]))
    if "optical" in logits and "sar" in logits:
        score_items.append(("OS", norm_weights[0] * logits["optical"] + norm_weights[2] * logits["sar"]))
    if "msi" in logits and "sar" in logits:
        score_items.append(("MS", norm_weights[1] * logits["msi"] + norm_weights[2] * logits["sar"]))
    if all(mod in logits for mod in ("optical", "msi", "sar")):
        score_items.append((
            "OMS",
            norm_weights[0] * logits["optical"]
            + norm_weights[1] * logits["msi"]
            + norm_weights[2] * logits["sar"],
        ))

    for name, score in score_items:
        metrics = _finalize_from_logits(score, labels, hierarchy_cpu)
        for k, v in metrics.items():
            result[f"{name}_{k}"] = v
    result["sample_ids"] = ref_ids[:10]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val_csv", default=DEFAULT_VAL_CSV)
    parser.add_argument("--test_csv", default=DEFAULT_TEST_CSV)
    parser.add_argument("--species_profile_path", default=DEFAULT_SPECIES_PROFILE)
    parser.add_argument("--semclip_ckpt_optical", default=DEFAULT_OPTICAL_CKPT)
    parser.add_argument("--semclip_ckpt_msi", default=DEFAULT_MSI_CKPT)
    parser.add_argument("--semclip_ckpt_sar", default=DEFAULT_SAR_CKPT)
    parser.add_argument("--weights", type=float, nargs=3, default=[1.0, 0.45, 0.05])
    parser.add_argument(
        "--only_modalities",
        nargs="+",
        choices=["optical", "msi", "sar"],
        default=["optical", "msi", "sar"],
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--logit_batch_size",
        type=int,
        default=0,
        help=(
            "Native SemCLIP logit collection batch size. 0 uses each checkpoint's "
            "saved official batch_size; use a positive value only for diagnostics."
        ),
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prototype_batch_size", type=int, default=128)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--image_root", default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--label_root", default=DEFAULT_LABEL_ROOT)
    parser.add_argument("--exp_root", default="outputs/experiments/forestclip/v13_50species")
    parser.add_argument("--exp_name", default="WeightedLogit-DirectSemCLIP-V13")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    exp_dir = Path(args.exp_root) / f"{timestamp}_{args.exp_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    optical_ckpt = _ckpt_state(args.semclip_ckpt_optical)
    optical_config = dict(optical_ckpt.get("config", {}))
    if optical_config.get("species_profile_path"):
        args.species_profile_path = optical_config["species_profile_path"]
    if optical_config.get("image_root"):
        args.image_root = optical_config["image_root"]
    if optical_config.get("label_root"):
        args.label_root = optical_config["label_root"]

    species_profiles = load_species_profiles(args.species_profile_path)
    train_ds = _dataset(
        "optical",
        args.train_csv,
        args.input_size,
        species_profiles,
        image_root=args.image_root,
        label_root=args.label_root,
    )
    text_queries = optical_ckpt.get("text_queries") or build_text_queries(train_ds)
    mappings = optical_ckpt.get("mappings") or build_label_mappings(text_queries)
    hierarchy_maps = build_species_hierarchy_maps(text_queries, mappings)

    val_metrics = _evaluate_split(
        "val",
        args.val_csv,
        train_ds,
        text_queries,
        mappings,
        hierarchy_maps,
        species_profiles,
        args,
        device,
    )
    test_metrics = _evaluate_split(
        "test",
        args.test_csv,
        train_ds,
        text_queries,
        mappings,
        hierarchy_maps,
        species_profiles,
        args,
        device,
    )

    results = {
        "method": "direct_semclip_weighted_logit",
        "description": (
            "Loads official full single-modal SemCLIP checkpoints and fuses "
            "their formal retrieval logits without rebuilding native branches "
            "inside the fusion wrapper."
        ),
        "args": vars(args),
        "num_classes": {level: len(mappings[level]) for level in MODEL_LEVELS},
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (exp_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Weighted-Logit Direct SemCLIP V13",
        "",
        "- 说明: 直接调用正式 O/MSI/SAR SemCLIP full model 的 retrieval logits；不经过 fusion wrapper native branch。",
        f"- Weights raw: `{args.weights}`",
        f"- Weights normalized: `{test_metrics['weights_normalized']}`",
        f"- Enabled modalities: `{args.only_modalities}`",
    ]
    for prefix in ("OMS", "OM", "OS", "MS", "O", "M", "S"):
        if f"{prefix}_species_top1" not in test_metrics:
            continue
        if f"{prefix}_species_top1" in val_metrics:
            lines.append(
                f"- Val {prefix} Top-1/Top-5: "
                f"{val_metrics[f'{prefix}_species_top1']:.2f} / "
                f"{val_metrics[f'{prefix}_species_top5']:.2f}"
            )
        lines.append(
            f"- Test {prefix} Top-1/Top-5: "
            f"{test_metrics[f'{prefix}_species_top1']:.2f} / "
            f"{test_metrics[f'{prefix}_species_top5']:.2f}"
        )
    lines.extend([
        f"- Results: `{exp_dir}`",
        "",
        "## Checkpoints",
        f"- Optical: `{args.semclip_ckpt_optical}`",
        f"- MSI: `{args.semclip_ckpt_msi}`",
        f"- SAR: `{args.semclip_ckpt_sar}`",
    ])
    (exp_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    if "OMS_species_top1" in test_metrics:
        print(
            "Direct SemCLIP WeightedLogit test: "
            f"{test_metrics['OMS_species_top1']:.2f}/"
            f"{test_metrics['OMS_species_top5']:.2f}"
        )
    elif "O_species_top1" in test_metrics:
        print(
            "Direct SemCLIP O-only test: "
            f"{test_metrics['O_species_top1']:.2f}/"
            f"{test_metrics['O_species_top5']:.2f}"
        )
    print(f"Results: {exp_dir}")


if __name__ == "__main__":
    main()
