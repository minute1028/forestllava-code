"""ForestCLIP V16 direct-score fusion training/evaluation.

This entry is intentionally separate from the V8/V13 fusion wrapper.  It uses
the same native-path SemCLIP logit collection as the formal WeightedLogit
evaluator, then trains only lightweight score/evidence fusion on cached logits.

Key invariant:
  O/M/S-only metrics are computed directly from formal single-modal SemCLIP
  retrieval logits.  No fusion module is allowed to alter those values.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from forestllava.common.data.species_profiles import load_species_profiles  # noqa: E402
from forestllava.stage2_fusion.model.fusion.score_evidence import (  # noqa: E402
    FixedWeightedLogit,
    ScoreEvidenceRouter,
)
from forestllava.common.model.class_prototype_bank import MODEL_LEVELS  # noqa: E402
from forestllava.stage2_fusion.training.encoder_loading import (  # noqa: E402
    DEFAULT_MSI_CKPT,
    DEFAULT_OPTICAL_CKPT,
    DEFAULT_SAR_CKPT,
    _assert_same_samples,
    _collect_logits,
    _dataset,
    _official_logit_batch_size,
)
from forestllava.common.data.forest_fusion_dataset import DEFAULT_SPECIES_PROFILE  # noqa: E402
from forestllava.common.data.forest_fusion_dataset import (  # noqa: E402
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
)
from forestllava.stage3_semalign_geo.semalign.train_single_modal import (  # noqa: E402
    DEFAULT_IMAGE_ROOT,
    DEFAULT_LABEL_ROOT,
    build_label_mappings,
    build_species_hierarchy_maps,
    build_text_queries,
    finalize_candidate_metrics,
    finalize_level_metrics,
    update_species_derived_metrics,
)


SUBSETS: Dict[str, Tuple[int, int, int]] = {
    "O": (1, 0, 0),
    "M": (0, 1, 0),
    "S": (0, 0, 1),
    "OM": (1, 1, 0),
    "OS": (1, 0, 1),
    "MS": (0, 1, 1),
    "OMS": (1, 1, 1),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_checkpoint_state(path: str) -> Mapping[str, object]:
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Checkpoint must be a mapping: {path}")
    return ckpt


def _slice_limit(data: Mapping[str, object], max_samples: Optional[int]) -> Dict[str, object]:
    if not max_samples or int(max_samples) <= 0:
        return dict(data)
    n = int(max_samples)
    out = dict(data)
    out["sample_ids"] = list(out["sample_ids"])[:n]
    out["logits"] = {k: v[:n] for k, v in out["logits"].items()}
    out["labels"] = {k: v[:n] for k, v in out["labels"].items()}
    return out


def _cache_file(args: argparse.Namespace, split_name: str, csv_path: str) -> Path:
    cache_root = Path(args.logit_cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    stem = Path(csv_path).stem
    max_key = ""
    if split_name == "train" and args.max_train_samples:
        max_key = f"_n{int(args.max_train_samples)}"
    elif split_name == "val" and args.max_val_samples:
        max_key = f"_n{int(args.max_val_samples)}"
    elif split_name == "test" and args.max_test_samples:
        max_key = f"_n{int(args.max_test_samples)}"
    key = (
        f"{split_name}_{stem}_"
        f"o{Path(args.semclip_ckpt_optical).parent.name}_"
        f"m{Path(args.semclip_ckpt_msi).parent.name}_"
        f"s{Path(args.semclip_ckpt_sar).parent.name}_"
        f"in{args.input_size}_"
        f"lbs{native_logit_batch_sizes(args)['optical']}-"
        f"{native_logit_batch_sizes(args)['msi']}-"
        f"{native_logit_batch_sizes(args)['sar']}"
        f"{max_key}.pt"
    )
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in key)
    return cache_root / safe


def native_logit_batch_sizes(args: argparse.Namespace) -> Dict[str, int]:
    """Return per-modality official batch sizes for native-logit collection."""
    return {
        "optical": _official_logit_batch_size(
            args.semclip_ckpt_optical, args.logit_batch_size, args.batch_size,
        ),
        "msi": _official_logit_batch_size(
            args.semclip_ckpt_msi, args.logit_batch_size, args.batch_size,
        ),
        "sar": _official_logit_batch_size(
            args.semclip_ckpt_sar, args.logit_batch_size, args.batch_size,
        ),
    }


def _cache_meta(args: argparse.Namespace, split_name: str, csv_path: str) -> Dict[str, object]:
    return {
        "split_name": split_name,
        "csv_path": str(csv_path),
        "input_size": int(args.input_size),
        "ckpts": {
            "optical": str(args.semclip_ckpt_optical),
            "msi": str(args.semclip_ckpt_msi),
            "sar": str(args.semclip_ckpt_sar),
        },
        "native_logit_batch_sizes": native_logit_batch_sizes(args),
    }


@torch.no_grad()
def collect_or_load_split_logits(
    split_name: str,
    csv_path: str,
    train_ds_for_aux,
    text_queries: List[Dict[str, str]],
    mappings: Mapping[str, Mapping[str, int]],
    species_profiles: Mapping[str, object],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    cache_path = _cache_file(args, split_name, csv_path)
    if args.use_logit_cache and cache_path.exists():
        data = torch.load(cache_path, map_location="cpu")
        if isinstance(data, Mapping):
            cached = dict(data)
            if cached.get("meta") == _cache_meta(args, split_name, csv_path):
                return cached

    max_samples = 0
    if split_name == "train":
        max_samples = int(args.max_train_samples or 0)
    elif split_name == "val":
        max_samples = int(args.max_val_samples or 0)
    elif split_name == "test":
        max_samples = int(args.max_test_samples or 0)
    datasets = {
        mod: _dataset(
            mod,
            csv_path,
            args.input_size,
            species_profiles,
            image_root=args.image_root,
            label_root=args.label_root,
        )
        for mod in ("optical", "msi", "sar")
    }
    if max_samples > 0:
        for ds in datasets.values():
            ds.samples = ds.samples[:max_samples]
    ref_ids = [str(s["sample_id"]) for s in datasets["optical"].samples]
    for mod in ("msi", "sar"):
        _assert_same_samples(ref_ids, [str(s["sample_id"]) for s in datasets[mod].samples], mod, split_name)

    logits: Dict[str, torch.Tensor] = {}
    labels = None
    logit_batch_sizes = native_logit_batch_sizes(args)
    for mod, ckpt in [
        ("optical", args.semclip_ckpt_optical),
        ("msi", args.semclip_ckpt_msi),
        ("sar", args.semclip_ckpt_sar),
    ]:
        mod_logits, mod_labels, sample_ids = _collect_logits(
            mod,
            ckpt,
            split_name,
            datasets[mod],
            train_ds_for_aux,
            text_queries,
            mappings,
            logit_batch_sizes[mod],
            args.num_workers,
            args.prototype_batch_size,
            device,
        )
        _assert_same_samples(ref_ids, sample_ids, mod, split_name)
        logits[mod] = mod_logits.cpu()
        if labels is None:
            labels = {level: value.cpu() for level, value in mod_labels.items()}

    assert labels is not None
    data = {
        "sample_ids": ref_ids,
        "logits": logits,
        "labels": labels,
        "meta": _cache_meta(args, split_name, csv_path),
    }
    if args.use_logit_cache:
        torch.save(data, cache_path)
    return data


def tensor_dataset(data: Mapping[str, object]) -> TensorDataset:
    logits = data["logits"]
    labels = data["labels"]
    stacked = torch.stack([logits[mod].float() for mod in ("optical", "msi", "sar")], dim=1)
    y = labels["species"].long()
    return TensorDataset(stacked, y)


def sample_modality_mask(batch_size: int, args: argparse.Namespace, device: torch.device) -> torch.Tensor:
    mask = torch.ones(batch_size, 3, device=device)
    if args.modality_dropout <= 0 and args.double_modality_dropout <= 0:
        return mask
    for i in range(batch_size):
        if random.random() < args.modality_dropout:
            drop = random.randrange(3)
            mask[i, drop] = 0
            if random.random() < args.double_modality_dropout:
                remain = [j for j in range(3) if j != drop]
                mask[i, random.choice(remain)] = 0
        if mask[i].sum() <= 0:
            mask[i, random.randrange(3)] = 1
    return mask


def score_rank_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    top1_margin: float,
    top5_margin: float,
    tau: float,
) -> torch.Tensor:
    scores = (scores.float() - scores.float().mean(dim=1, keepdim=True)) / scores.float().std(
        dim=1, keepdim=True,
    ).clamp_min(1.0)
    num_classes = scores.size(1)
    pos = scores.gather(1, labels.view(-1, 1)).squeeze(1)
    class_ids = torch.arange(num_classes, device=scores.device).view(1, -1)
    masked = scores.masked_fill(class_ids.eq(labels.view(-1, 1)), float("-inf"))
    top1 = masked.max(dim=1).values
    topk = masked.topk(min(5, num_classes - 1), dim=1).values[:, -1]
    tau = max(float(tau), 0.10)
    return (
        F.softplus((top1 + float(top1_margin) - pos) / tau).mean()
        + F.softplus((topk + float(top5_margin) - pos) / tau).mean()
    )


def hierarchy_score_loss(
    scores: torch.Tensor,
    labels: Mapping[str, torch.Tensor],
    hierarchy_maps: Mapping[str, torch.Tensor],
    weights: Tuple[float, float, float],
) -> torch.Tensor:
    total = scores.new_tensor(0.0)
    for level, map_key, weight in [
        ("genus", "species_to_genus", weights[0]),
        ("family", "species_to_family", weights[1]),
        ("level0", "species_to_level0", weights[2]),
    ]:
        if weight <= 0:
            continue
        species_to_level = hierarchy_maps[map_key].to(scores.device)
        num_level = int(species_to_level.max().item()) + 1
        level_logits = scores.new_full((scores.size(0), num_level), -1e4)
        for idx in range(num_level):
            mask = species_to_level.eq(idx)
            if mask.any():
                level_logits[:, idx] = scores[:, mask].max(dim=1).values
        total = total + float(weight) * F.cross_entropy(level_logits.float(), labels[level].to(scores.device))
    return total


def completion_loss(
    output: Mapping[str, torch.Tensor],
    native_logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    pseudo_mask = output.get("pseudo_mask")
    completed = output.get("completed_logits")
    if not isinstance(pseudo_mask, torch.Tensor) or not isinstance(completed, torch.Tensor):
        return native_logits.new_tensor(0.0)
    missing = pseudo_mask > 0
    if not missing.any():
        return native_logits.new_tensor(0.0)
    student = completed[missing] / max(float(temperature), 1e-3)
    teacher = native_logits.to(completed.device)[missing] / max(float(temperature), 1e-3)
    return F.kl_div(
        F.log_softmax(student.float(), dim=-1),
        F.softmax(teacher.float().detach(), dim=-1),
        reduction="batchmean",
    ) * (float(temperature) ** 2)


def _empty_level_bucket() -> Tuple[Dict[str, Dict[str, int]], Dict[str, int]]:
    level_bucket = {level: {"correct1": 0, "correct5": 0, "total": 0} for level in MODEL_LEVELS}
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


@torch.no_grad()
def metrics_from_scores(
    scores: torch.Tensor,
    labels: Mapping[str, torch.Tensor],
    hierarchy_maps: Mapping[str, torch.Tensor],
) -> Dict[str, float]:
    level_bucket, cand_bucket = _empty_level_bucket()
    update_species_derived_metrics(scores.cpu(), labels, level_bucket, cand_bucket, hierarchy_maps)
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
        **candidate,
    }


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    data: Mapping[str, object],
    hierarchy_maps: Mapping[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> Dict[str, object]:
    labels = {level: value.cpu() for level, value in data["labels"].items()}
    logits = data["logits"]
    results: Dict[str, object] = {"num_samples": len(data["sample_ids"])}

    # Exact single-modal metrics: never pass these through a fusion module.
    for name, mod in [("O", "optical"), ("M", "msi"), ("S", "sar")]:
        m = metrics_from_scores(logits[mod].float(), labels, hierarchy_maps)
        for key, value in m.items():
            results[f"{name}_{key}"] = value

    stacked = torch.stack([logits[mod].float() for mod in ("optical", "msi", "sar")], dim=1)
    all_weights: Dict[str, List[torch.Tensor]] = {subset: [] for subset in SUBSETS if subset not in {"O", "M", "S"}}
    for subset, mask_tuple in SUBSETS.items():
        if subset in {"O", "M", "S"}:
            continue
        preds: List[torch.Tensor] = []
        for start in range(0, stacked.size(0), batch_size):
            batch_logits = stacked[start:start + batch_size].to(device)
            mask = torch.tensor(mask_tuple, dtype=torch.float32, device=device).view(1, 3).expand(batch_logits.size(0), -1)
            out = model(batch_logits, modality_mask=mask)
            preds.append(out["scores"].detach().cpu())
            all_weights[subset].append(out["weights"].detach().cpu())
        scores = torch.cat(preds, dim=0)
        m = metrics_from_scores(scores, labels, hierarchy_maps)
        for key, value in m.items():
            results[f"{subset}_{key}"] = value
        weights = torch.cat(all_weights[subset], dim=0)
        for idx, mod in enumerate(("optical", "msi", "sar")):
            results[f"{subset}_weight_{mod}_mean"] = round(float(weights[:, idx].mean().item()), 4)
            results[f"{subset}_weight_{mod}_std"] = round(float(weights[:, idx].std().item()), 4)

    # Diagnostics relative to exact optical formal logits.
    optical_top1 = logits["optical"].argmax(dim=1)
    optical_top5 = logits["optical"].topk(5, dim=1).indices
    oms_scores = []
    for start in range(0, stacked.size(0), batch_size):
        batch_logits = stacked[start:start + batch_size].to(device)
        mask = torch.ones(batch_logits.size(0), 3, device=device)
        oms_scores.append(model(batch_logits, modality_mask=mask)["scores"].detach().cpu())
    oms_scores_t = torch.cat(oms_scores, dim=0)
    fused_top1 = oms_scores_t.argmax(dim=1)
    fused_top5 = oms_scores_t.topk(5, dim=1).indices
    species_label = labels["species"]
    optical_correct = optical_top1.eq(species_label)
    fused_correct = fused_top1.eq(species_label)
    if optical_correct.any():
        preserve = fused_correct[optical_correct].float().mean().item() * 100
        results["optical_correct_preserve_rate"] = round(preserve, 2)
        results["optical_correct_break_rate"] = round(100.0 - preserve, 2)
    if (~optical_correct).any():
        results["optical_wrong_repair_rate"] = round(fused_correct[~optical_correct].float().mean().item() * 100, 2)
    union_hit = (torch.cat([optical_top5, fused_top5], dim=1) == species_label.view(-1, 1)).any(dim=1)
    results["top5_union_recall"] = round(union_hit.float().mean().item() * 100, 2)
    return results


def build_model(args: argparse.Namespace, num_species: int) -> torch.nn.Module:
    if args.mode in {"weighted", "v0b"}:
        return FixedWeightedLogit(tuple(args.prior_weights))
    if args.mode == "router":
        return ScoreEvidenceRouter(
            num_classes=num_species,
            prior_weights=tuple(args.prior_weights),
            router_hidden=args.router_hidden,
            router_residual_init=args.router_residual_init,
            candidate_support_topk=args.candidate_support_topk,
            candidate_support_scale=args.candidate_support_scale,
            enable_completion=args.enable_completion.lower() == "true",
            pseudo_weight_bias_init=args.pseudo_weight_bias_init,
        )
    raise ValueError(f"Unsupported mode={args.mode}")


def train_router(
    model: torch.nn.Module,
    train_data: Mapping[str, object],
    val_data: Mapping[str, object],
    hierarchy_maps: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    exp_dir: Path,
) -> Tuple[Optional[Path], Dict[str, object]]:
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return None, {}
    optimizer = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(tensor_dataset(train_data), batch_size=args.batch_size, shuffle=True, num_workers=0)
    best_score = -1.0
    best_epoch = -1
    best_path = exp_dir / "best_model.pth"
    history: List[Dict[str, object]] = []
    no_improve = 0
    hierarchy_device = {k: v.to(device) for k, v in hierarchy_maps.items()}

    for epoch in range(args.epochs):
        model.train()
        losses: List[float] = []
        for native_logits, species in tqdm(loader, desc=f"V16 epoch {epoch}", leave=False):
            native_logits = native_logits.to(device)
            species = species.to(device)
            mask = sample_modality_mask(native_logits.size(0), args, device)
            labels = {"species": species}
            optimizer.zero_grad(set_to_none=True)
            out = model(native_logits, modality_mask=mask)
            loss = args.score_retrieval_weight * F.cross_entropy(out["scores"].float(), species)
            if args.rank_weight > 0:
                loss = loss + args.rank_weight * score_rank_loss(
                    out["scores"], species, args.rank_top1_margin, args.rank_top5_margin, args.rank_tau,
                )
            if args.score_hier_weight > 0:
                # Build hierarchy labels from species ids for the current batch.
                sp_cpu = species.detach().cpu()
                labels.update({
                    "genus": hierarchy_maps["species_to_genus"][sp_cpu].to(device),
                    "family": hierarchy_maps["species_to_family"][sp_cpu].to(device),
                    "level0": hierarchy_maps["species_to_level0"][sp_cpu].to(device),
                })
                loss = loss + args.score_hier_weight * hierarchy_score_loss(
                    out["scores"], labels, hierarchy_device, tuple(args.score_hier_level_weights),
                )
            if args.prior_weight > 0 and hasattr(model, "prior_loss"):
                loss = loss + args.prior_weight * model.prior_loss(out["weights"], modality_mask=mask)
            if args.completion_weight > 0:
                loss = loss + args.completion_weight * completion_loss(
                    out, native_logits, mask, args.completion_temperature,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite V16 loss at epoch {epoch}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        val_metrics = evaluate_model(model, val_data, hierarchy_maps, device, args.eval_batch_size)
        val_score = float(val_metrics.get("OMS_species_top1", 0.0)) + 0.10 * float(
            val_metrics.get("OMS_species_top5", 0.0)
        )
        item = {
            "epoch": epoch,
            "train_loss": round(sum(losses) / max(1, len(losses)), 6),
            "val_OMS_top1": val_metrics.get("OMS_species_top1"),
            "val_OMS_top5": val_metrics.get("OMS_species_top5"),
            "val_score": round(val_score, 4),
        }
        history.append(item)
        print(
            f"epoch={epoch} loss={item['train_loss']:.4f} "
            f"val_OMS={item['val_OMS_top1']}/{item['val_OMS_top5']}"
        )
        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "best_epoch": best_epoch}, best_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                break

    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return best_path if best_path.exists() else None, {"history": history, "best_epoch": best_epoch}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["weighted", "v0b", "router"],
        default="router",
        help="Use 'weighted' for the formal WeightedLogit baseline; 'v0b' is kept only as a legacy alias.",
    )
    parser.add_argument("--train_csv", default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val_csv", default=DEFAULT_VAL_CSV)
    parser.add_argument("--test_csv", default=DEFAULT_TEST_CSV)
    parser.add_argument("--species_profile_path", default=DEFAULT_SPECIES_PROFILE)
    parser.add_argument("--semclip_ckpt_optical", default=DEFAULT_OPTICAL_CKPT)
    parser.add_argument("--semclip_ckpt_msi", default=DEFAULT_MSI_CKPT)
    parser.add_argument("--semclip_ckpt_sar", default=DEFAULT_SAR_CKPT)
    parser.add_argument("--image_root", default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--label_root", default=DEFAULT_LABEL_ROOT)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--logit_cache_root", default="outputs/experiments/stage2/score_evidence_logit_cache")
    parser.add_argument("--use_logit_cache", type=lambda x: str(x).lower() == "true", default=True)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_val_samples", type=int, default=0)
    parser.add_argument("--max_test_samples", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument(
        "--logit_batch_size",
        type=int,
        default=0,
        help=(
            "Native SemCLIP logit collection batch size. 0 uses each checkpoint's "
            "saved official batch_size; positive values are diagnostic overrides."
        ),
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prototype_batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prior_weights", type=float, nargs=3, default=[1.0, 0.45, 0.05])
    parser.add_argument("--score_retrieval_weight", type=float, default=1.0)
    parser.add_argument("--rank_weight", type=float, default=0.12)
    parser.add_argument("--rank_top1_margin", type=float, default=0.02)
    parser.add_argument("--rank_top5_margin", type=float, default=0.05)
    parser.add_argument("--rank_tau", type=float, default=0.12)
    parser.add_argument("--score_hier_weight", type=float, default=0.04)
    parser.add_argument("--score_hier_level_weights", type=float, nargs=3, default=[0.45, 0.35, 0.20])
    parser.add_argument("--prior_weight", type=float, default=0.05)
    parser.add_argument("--completion_weight", type=float, default=0.06)
    parser.add_argument("--completion_temperature", type=float, default=2.0)
    parser.add_argument("--modality_dropout", type=float, default=0.30)
    parser.add_argument("--double_modality_dropout", type=float, default=0.10)
    parser.add_argument("--router_hidden", type=int, default=96)
    parser.add_argument("--router_residual_init", type=float, default=-2.4)
    parser.add_argument("--candidate_support_topk", type=int, default=5)
    parser.add_argument("--candidate_support_scale", type=float, default=0.025)
    parser.add_argument("--enable_completion", default="true")
    parser.add_argument("--pseudo_weight_bias_init", type=float, default=-1.15)
    parser.add_argument("--exp_root", default="outputs/experiments/stage2/score_evidence")
    parser.add_argument("--ckpt_root", default="outputs/checkpoints/stage2/score_evidence")
    parser.add_argument("--exp_name", default="ForestCLIP-EvidenceMoE-V16")
    args = parser.parse_args()
    if args.mode == "v0b":
        args.mode = "weighted"

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    exp_dir = Path(args.exp_root) / f"{timestamp}_{args.exp_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    Path(args.ckpt_root).mkdir(parents=True, exist_ok=True)

    optical_ckpt = _load_checkpoint_state(args.semclip_ckpt_optical)
    optical_config = dict(optical_ckpt.get("config", {}))
    if optical_config.get("species_profile_path"):
        args.species_profile_path = optical_config["species_profile_path"]
    if optical_config.get("image_root"):
        args.image_root = optical_config["image_root"]
    if optical_config.get("label_root"):
        args.label_root = optical_config["label_root"]
    args.native_logit_batch_sizes = native_logit_batch_sizes(args)

    species_profiles = load_species_profiles(args.species_profile_path)
    train_ds_for_aux = _dataset(
        "optical",
        args.train_csv,
        args.input_size,
        species_profiles,
        image_root=args.image_root,
        label_root=args.label_root,
    )
    text_queries = optical_ckpt.get("text_queries") or build_text_queries(train_ds_for_aux)
    mappings = optical_ckpt.get("mappings") or build_label_mappings(text_queries)
    hierarchy_maps = build_species_hierarchy_maps(text_queries, mappings)

    train_data: Dict[str, object] = {"sample_ids": [], "logits": {}, "labels": {}}
    if args.mode == "router":
        train_data = collect_or_load_split_logits(
            "train", args.train_csv, train_ds_for_aux, text_queries, mappings, species_profiles, args, device,
        )
    val_data = collect_or_load_split_logits(
        "val", args.val_csv, train_ds_for_aux, text_queries, mappings, species_profiles, args, device,
    )
    test_data = collect_or_load_split_logits(
        "test", args.test_csv, train_ds_for_aux, text_queries, mappings, species_profiles, args, device,
    )
    train_data = _slice_limit(train_data, args.max_train_samples)
    val_data = _slice_limit(val_data, args.max_val_samples)
    test_data = _slice_limit(test_data, args.max_test_samples)

    model = build_model(args, len(mappings["species"])).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {getattr(model, 'official_name', model.__class__.__name__)}")
    print(f"Trainable params: {trainable:,}")

    train_info: Dict[str, object] = {}
    best_path = None
    if args.mode == "router" and trainable > 0 and len(train_data["sample_ids"]) > 0:
        best_path, train_info = train_router(model, train_data, val_data, hierarchy_maps, args, device, exp_dir)

    val_metrics = evaluate_model(model, val_data, hierarchy_maps, device, args.eval_batch_size)
    test_metrics = evaluate_model(model, test_data, hierarchy_maps, device, args.eval_batch_size)

    results = {
        "method": f"forestclip_v16_{args.mode}",
        "description": (
            "DirectSemCLIP-native score/evidence fusion. O/M/S-only metrics are exact "
            "single-modal retrieval logits; fusion is only applied to OM/OS/MS/OMS."
        ),
        "args": vars(args),
        "num_classes": {level: len(mappings[level]) for level in MODEL_LEVELS},
        "trainable_params": trainable,
        "checkpoint": str(best_path) if best_path else "",
        **train_info,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (exp_dir / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"# ForestCLIP V16 {args.mode}",
        "",
        f"- Model: `{getattr(model, 'official_name', model.__class__.__name__)}`",
        f"- Trainable params: `{trainable}`",
        f"- Best checkpoint: `{best_path or ''}`",
        "- Score source: DirectSemCLIP formal native retrieval logits",
        "- Invariant: O/M/S-only metrics are not passed through fusion modules",
        "",
        "## Test species retrieval",
        "",
        "| Subset | Top-1 | Top-5 |",
        "|---|---:|---:|",
    ]
    for subset in ("O", "M", "S", "OM", "OS", "MS", "OMS"):
        lines.append(
            f"| {subset} | {test_metrics.get(f'{subset}_species_top1', 'NA')} | "
            f"{test_metrics.get(f'{subset}_species_top5', 'NA')} |"
        )
    lines.extend([
        "",
        "## Diagnostics",
        "",
        f"- optical_correct_preserve_rate: {test_metrics.get('optical_correct_preserve_rate', 'NA')}",
        f"- optical_correct_break_rate: {test_metrics.get('optical_correct_break_rate', 'NA')}",
        f"- optical_wrong_repair_rate: {test_metrics.get('optical_wrong_repair_rate', 'NA')}",
        f"- top5_union_recall: {test_metrics.get('top5_union_recall', 'NA')}",
        "",
        f"- Metrics: `{exp_dir / 'metrics.json'}`",
    ])
    (exp_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"V16 test OMS: {test_metrics.get('OMS_species_top1')}/{test_metrics.get('OMS_species_top5')}")
    print(f"V16 test O/M/S: {test_metrics.get('O_species_top1')}/{test_metrics.get('M_species_top1')}/{test_metrics.get('S_species_top1')}")
    print(f"Results: {exp_dir}")


if __name__ == "__main__":
    main()
