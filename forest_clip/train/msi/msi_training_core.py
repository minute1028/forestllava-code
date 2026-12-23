"""Shared training loop for the MSI V7 encoder."""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from forest_clip.data.forest_tif_dataset import ForestTifDataset
from forest_clip.losses.msi.hierarchical_losses import ForestMSILoss
from forest_clip.model.msi.assets import DEFAULT_DECUR_MSI_CKPT
from forest_clip.model.hierarchy_heads import build_label_mappings, text_to_labels
from forest_clip.model.msi.msi_spectral_set_encoder_v7 import ForestMSISpectralSetEncoderV7
from forest_clip.train.msi import msi_training_utils as msi_utils


DEFAULT_TRAIN_CSV = "data/forestllava_dataset/验证子数据集/validation_train_50species.csv"
DEFAULT_VAL_CSV = "data/forestllava_dataset/验证子数据集/validation_val_50species.csv"
DEFAULT_TEST_CSV = "data/forestllava_dataset/验证子数据集/validation_test_50species.csv"
DEFAULT_IMAGE_ROOT = "data/forestllava_dataset/遥感影像"
DEFAULT_LABEL_ROOT = "data/forestllava_dataset/标签"
DEFAULT_CHECKPOINT = "artifacts/pretrained/GGTClip/GGT_6M.pth"
DEFAULT_CLIP_MODEL = "artifacts/pretrained/CLIP/clip-vit-base-patch16"
DEFAULT_CKPT_ROOT = "artifacts/checkpoints/forestclip_msi/spectralsetv7_50species"
DEFAULT_EXP_ROOT = "outputs/experiments/forestclip/msi_spectralsetv7_50species"


LEVELS = msi_utils.LEVELS
_to_short_keys = msi_utils._to_short_keys
build_text_queries = msi_utils.build_text_queries
build_hierarchy_maps = msi_utils.build_hierarchy_maps
ModelEMA = msi_utils.ModelEMA
validate = msi_utils.validate


def _json_safe(obj: Any) -> Any:
    """Convert labels and text metadata into types supported by JSON and PyTorch checkpoints."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _invert_mapping(mapping: dict[str, int]) -> dict[str, str]:
    return {str(v): str(k) for k, v in mapping.items()}


def build_label_metadata(text_queries: dict, label_mappings: dict) -> dict[str, Any]:
    """Save the training-time class order to preserve classifier row alignment during later loading."""
    safe_queries = _json_safe(text_queries)
    safe_mappings = _json_safe(label_mappings)
    return {
        "label_mappings": safe_mappings,
        "text_queries": safe_queries,
        "idx_to_label": {level: _invert_mapping(mapping) for level, mapping in safe_mappings.items()},
        "label_to_idx": safe_mappings,
        "class_order": {
            level: [
                name for name, _ in sorted(mapping.items(), key=lambda item: int(item[1]))
            ]
            for level, mapping in safe_mappings.items()
        },
        "num_classes": {level: len(mapping) for level, mapping in safe_mappings.items()},
        "mapping_source": "train_dataset_first_occurrence_order",
        "mapping_required_for_head_eval": True,
    }


def _atomic_torch_save(obj, target_path: str) -> None:
    """Save a checkpoint atomically to avoid partially written files."""
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_ckpt_", suffix=".pth", dir=target_dir)
    os.close(fd)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def train(args) -> None:
    if args.seed is not None:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(f"随机种子: {args.seed} (完全确定性模式)")
    else:
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.mixed_precision and device.type == "cuda")
    use_spatial = not args.no_spatial_mixer
    use_indices = not args.no_indices
    use_geo = not args.no_geo_augment
    use_text = not args.no_text_contrastive
    use_cons = not args.no_cons
    clip_active = use_text and args.w_clip > 0
    primary_eval_mode = "retrieval" if (args.eval_mode == "auto" and clip_active) else ("head" if args.eval_mode == "auto" else args.eval_mode)

    model_log_prefix = getattr(args, "model_log_prefix", "v7")
    component_desc = getattr(
        args,
        "component_desc",
        "pixel_encoder + "
        + ("RawSpatialBranch" if use_spatial else "NO_SPATIAL")
        + " + DeCUR-RN50-MS + ResidualFusion",
    )
    summary_model_name = getattr(args, "summary_model_name", "ForestMSISpectralSetEncoderV7")
    default_full_tag = getattr(args, "default_full_tag", "v7_decur_full")
    mode_parts = [model_log_prefix]
    mode_parts.append("spatial" if use_spatial else "pixel-only")
    mode_parts.append(f"decur-{args.decur_train_mode}")
    mode_name = "-".join(mode_parts)

    print(f"设备: {device}")
    print(f"模式: {mode_name}")
    print(f"配置: BF16={args.mixed_precision}  grad_accum={args.grad_accum_steps}  EMA={args.ema_decay}  "
          f"label_smooth={args.label_smoothing}  indices={use_indices}  text_contrastive={use_text}")
    print(f"组件: {component_desc}")
    print(f"DeCUR: ckpt={args.decur_checkpoint_path}  train_mode={args.decur_train_mode}  resize={args.decur_resize_to}")
    print(f"层级一致性: {'label-aware' if use_cons else 'OFF'}  w_cons={args.w_cons if use_cons else 0.0}  warmup={args.consistency_warmup_epochs if use_cons else 0}")
    print(f"增强: band_dropout={args.band_dropout}  spectral_noise={args.spectral_noise_std}"
          + (f"  geo_augment(p={args.geo_augment_prob})" if use_geo else "  geo_augment=OFF")
          + f"  brightness=[{args.brightness_min},{args.brightness_max}]"
          + f"  contrast=[{args.contrast_min},{args.contrast_max}]")
    print(f"验证主口径: {primary_eval_mode}  (w_clip={args.w_clip}, text_encoder={'ON' if use_text else 'OFF'})")

    train_ds = ForestTifDataset(
        "多光谱", "训练集", csv_path=args.train_csv,
        image_root=args.image_root, label_root=args.label_root,
        max_samples=args.max_train_samples,
    )
    val_ds = ForestTifDataset(
        "多光谱", "验证集", csv_path=args.val_csv,
        image_root=args.image_root, label_root=args.label_root,
        max_samples=args.max_val_samples,
    )
    test_ds = ForestTifDataset(
        "多光谱", "测试集", csv_path=args.test_csv,
        image_root=args.image_root, label_root=args.label_root,
        max_samples=args.max_test_samples,
    )
    train_loader = train_ds.create_dataloader(args.batch_size, args.num_workers, shuffle=True)
    val_loader = val_ds.create_dataloader(args.batch_size, args.num_workers, shuffle=False)
    test_loader = test_ds.create_dataloader(args.batch_size, args.num_workers, shuffle=False)

    text_queries = build_text_queries(train_ds)
    text_queries_short = _to_short_keys(text_queries)
    label_mappings = build_label_mappings(text_queries_short)
    label_metadata = build_label_metadata(text_queries_short, label_mappings)

    hierarchy_maps = build_hierarchy_maps(text_queries) if use_cons else None
    if hierarchy_maps is not None:
        print(f"层级映射: species→genus {hierarchy_maps['species_to_genus'].shape}, "
              f"genus→family {hierarchy_maps['genus_to_family'].shape}, "
              f"family→level0 {hierarchy_maps['family_to_level0'].shape}")

    eff_batch = args.batch_size * args.grad_accum_steps
    print(f"训练: {len(train_ds)} / 验证: {len(val_ds)} / 测试: {len(test_ds)} / 候选文本: {len(text_queries)}")
    print(f"有效 batch: {args.batch_size} × {args.grad_accum_steps} = {eff_batch}")

    model = ForestMSISpectralSetEncoderV7(
        in_channels=12,
        feature_dim=args.feature_dim,
        pixel_embed_dim=args.pixel_embed_dim,
        use_indices=use_indices,
        use_multiscale_conv=not args.no_multiscale,
        spatial_hidden_dim=getattr(args, 'spatial_hidden_dim', 128),
        spatial_alpha_init=getattr(args, 'spatial_alpha_init', 0.30),
        decur_alpha_init=getattr(args, 'spectral_alpha_init', getattr(args, 'decur_alpha_init', 0.30)),
        spectral_alpha_init=getattr(args, 'spectral_alpha_init', getattr(args, 'decur_alpha_init', 0.30)),
        use_spatial_mixer=use_spatial,
        perceiver_queries=args.perceiver_queries,
        perceiver_layers=args.perceiver_layers,
        perceiver_heads=args.perceiver_heads,
        band_dropout=args.band_dropout,
        index_dropout=args.index_dropout,
        spectral_noise_std=args.spectral_noise_std,
        geo_augment_prob=0.0 if args.no_geo_augment else args.geo_augment_prob,
        brightness_range=(args.brightness_min, args.brightness_max),
        contrast_range=(args.contrast_min, args.contrast_max),
        dropout=args.dropout,
        num_level0=max(label_mappings["level0"].values()) + 1 if label_mappings["level0"] else 4,
        num_family=max(label_mappings["family"].values()) + 1 if label_mappings["family"] else 25,
        num_genus=max(label_mappings["genus"].values()) + 1 if label_mappings["genus"] else 30,
        num_species=max(label_mappings["species"].values()) + 1 if label_mappings["species"] else 50,
        use_text_contrastive=use_text,
        checkpoint_path=args.checkpoint_path if use_text else None,
        clip_model_name=args.clip_model_name,
        local_files_only=args.local_files_only,
        decur_checkpoint_path=args.decur_checkpoint_path,
        decur_train_mode=args.decur_train_mode,
        decur_resize_to=args.decur_resize_to,
        decur_lora_r=getattr(args, "decur_lora_r", 4),
        decur_lora_alpha=getattr(args, "decur_lora_alpha", 8.0),
        decur_lora_dropout=getattr(args, "decur_lora_dropout", 0.05),
        decur_lora_scope=getattr(args, "decur_lora_scope", "layer4"),
        decur_alpha_max=getattr(args, "decur_alpha_max", 0.35),
        use_center_pool=bool(getattr(args, "use_center_pool", True)),
        center_pool_strength=getattr(args, "center_pool_strength", 0.35),
        use_center_input_prior=bool(getattr(args, "use_center_input_prior", True)),
        center_input_strength=getattr(args, "center_input_strength", 0.12),
        use_center_token_dropout=bool(getattr(args, "use_center_token_dropout", False)),
        center_token_dropout=float(getattr(args, "center_token_dropout", 0.0)),
        use_decur_aux=not bool(getattr(args, "no_decur_aux", False)),
        use_learned_resizer=not bool(getattr(args, "no_learned_resizer", False)),
        use_graph_prior=bool(getattr(args, "use_graph_prior", False)),
        only_decur=bool(getattr(args, "only_decur", False)),
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    parameter_breakdown = model.parameter_breakdown() if hasattr(model, "parameter_breakdown") else {}
    print(f"参数: {total:,} total / {trainable:,} trainable ({trainable/total*100:.1f}%)")

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    if hasattr(model, 'parameter_groups'):
        head_lr = getattr(args, 'head_lr', args.lr)
        backbone_lr = getattr(args, 'backbone_lr', args.lr * 0.2)
        optimizer = AdamW(model.parameter_groups(args.lr, head_lr, backbone_lr),
                          lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    else:
        optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=args.plateau_patience, min_lr=1e-6)
    criterion = ForestMSILoss(
        temperature=args.temperature,
        label_smoothing=args.label_smoothing,
        w_clip=args.w_clip,
        w_hce=args.w_hce,
        w_sup=args.w_sup,
        w_cons=args.w_cons,
        label_aware_cons=True,
    )
    criterion.w_cons = 0.0

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    ablation_parts = []
    if args.no_hce:
        ablation_parts.append("no_hce")
    if args.no_sup:
        ablation_parts.append("no_sup")
    if args.no_cons:
        ablation_parts.append("no_cons")
    if args.no_indices:
        ablation_parts.append("no_indices")
    if args.no_text_contrastive:
        ablation_parts.append("no_textcon")
    if args.no_spatial_mixer:
        ablation_parts.append("no_spatial")
    ablation_parts.append(f"decur_{args.decur_train_mode}")
    exp_tag = getattr(args, "exp_tag_override", None) or ("_".join(ablation_parts) if ablation_parts else default_full_tag)
    exp_name = f"{timestamp}_{exp_tag}"
    ckpt_dir = os.path.join(args.checkpoint_root or DEFAULT_CKPT_ROOT, exp_name)
    log_dir = os.path.join(args.experiment_root or DEFAULT_EXP_ROOT, exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, "best_model.pth")

    best_metric = -1.0
    best_epoch = -1
    patience = 0
    history = []
    best_state_dict_cpu = None

    for epoch in range(args.epochs):
        if epoch < args.warmup_epochs:
            current_lr = args.lr * (epoch + 1) / args.warmup_epochs
            for g in optimizer.param_groups:
                g["lr"] = current_lr
        else:
            current_lr = optimizer.param_groups[0]["lr"]

        effective_w_cons = args.w_cons * min(1.0, (epoch + 1) / args.consistency_warmup_epochs) if (use_cons and args.consistency_warmup_epochs > 0) else args.w_cons
        criterion.w_cons = effective_w_cons

        model.train()
        epoch_loss = 0.0
        epoch_nan = 0
        valid_batches = 0
        grad_accum_counter = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for images, text_data, aux_data, img_mask, aux_mask in pbar:
            images = images.to(device).float()
            img_mask = img_mask.to(device)
            aux_mask = aux_mask.to(device)
            labels = text_to_labels(_to_short_keys(text_data), label_mappings)
            labels = {k: v.to(device) for k, v in labels.items()}

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_contrastive(images, text_data, aux_data, img_mask, aux_mask)
                loss, loss_dict = criterion(
                    out["global_feature"].float(), out["text_features"].float(),
                    {k: v.float() for k, v in out["logits"].items()}, labels,
                    use_hce=not args.no_hce, use_sup=not args.no_sup, use_cons=use_cons,
                    hierarchy_maps=hierarchy_maps,
                )
            else:
                out = model.forward_contrastive(images, text_data, aux_data, img_mask, aux_mask)
                loss, loss_dict = criterion(
                    out["global_feature"], out["text_features"], out["logits"], labels,
                    use_hce=not args.no_hce, use_sup=not args.no_sup, use_cons=use_cons,
                    hierarchy_maps=hierarchy_maps,
                )

            if torch.isnan(loss) or torch.isinf(loss):
                epoch_nan += 1
                continue

            loss = loss / args.grad_accum_steps
            loss.backward()
            grad_accum_counter += 1

            if grad_accum_counter >= args.grad_accum_steps:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad()
                grad_accum_counter = 0
                if ema is not None:
                    ema.update()

            epoch_loss += loss_dict.get("total", 0.0)
            valid_batches += 1
            pbar.set_postfix({k: f"{v:.4f}" for k, v in loss_dict.items()})

        if grad_accum_counter > 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip_norm)
            optimizer.step()
            optimizer.zero_grad()
            if ema is not None:
                ema.update()

        avg_loss = epoch_loss / max(valid_batches, 1)
        if epoch_nan > len(train_loader) * 0.3:
            print(f"  ⚠ 过多 NaN ({epoch_nan}/{len(train_loader)}), 略过本轮")
            continue

        if ema is not None:
            ema.apply()
        val_result = validate(model, val_loader, text_queries, label_mappings, device, primary_mode=primary_eval_mode, report_both=True)
        if ema is not None:
            ema.restore()

        primary_metrics = val_result["primary"]
        current_score = primary_metrics["species"]["top1"]

        if epoch >= args.warmup_epochs:
            scheduler.step(current_score)
        retrieval_metrics = val_result["retrieval"]
        head_metrics = val_result["head"]
        sa = val_result.get("spatial_alpha", None)
        fs = val_result.get("fusion_residual_scale", None)
        sa_str = f"  α={sa:.4f}" if sa is not None else ""
        fs_str = f"  decur={fs:.4f}" if fs is not None else ""
        wc_str = f"  w_cons={effective_w_cons:.4f}" if use_cons else ""
        prefix = "ret" if val_result["primary_mode"] == "retrieval" else "head"
        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}  lr={current_lr:.2e}  "
              f"{prefix}_l0={primary_metrics['level0']['top1']:.1f}%  "
              f"{prefix}_fam={primary_metrics['family']['top1']:.1f}%  "
              f"{prefix}_gen={primary_metrics['genus']['top1']:.1f}%  "
              f"{prefix}_sp={current_score:.1f}%" + sa_str + fs_str + wc_str)
        if retrieval_metrics is not None and head_metrics is not None:
            print(f"          retrieval: l0={retrieval_metrics['level0']['top1']:.1f}%  "
                  f"fam={retrieval_metrics['family']['top1']:.1f}%  gen={retrieval_metrics['genus']['top1']:.1f}%  "
                  f"sp={retrieval_metrics['species']['top1']:.1f}%")
            print(f"          head:      l0={head_metrics['level0']['top1']:.1f}%  "
                  f"fam={head_metrics['family']['top1']:.1f}%  gen={head_metrics['genus']['top1']:.1f}%  "
                  f"sp={head_metrics['species']['top1']:.1f}%")

        history.append({"epoch": epoch + 1, "val_result": val_result, "loss": avg_loss, "primary_mode": val_result["primary_mode"]})
        if current_score > best_metric:
            best_metric = current_score
            best_epoch = epoch + 1
            patience = 0
            if ema is not None:
                ema.apply()
            best_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_result": val_result,
                "best_metric": best_metric,
                "args": vars(args),
                "label_metadata": label_metadata,
                "label_mappings": label_metadata["label_mappings"],
                "text_queries": label_metadata["text_queries"],
                "idx_to_label": label_metadata["idx_to_label"],
                "label_to_idx": label_metadata["label_to_idx"],
                "class_order": label_metadata["class_order"],
                "num_classes": label_metadata["num_classes"],
            }
            _atomic_torch_save(best_payload, best_ckpt_path)
            best_state_dict_cpu = {
                k: v.detach().cpu().clone()
                for k, v in best_payload["model_state_dict"].items()
            }
            if ema is not None:
                ema.restore()
            print(f"  ✓ 新最优 (species={best_metric:.2f}%)")
        else:
            patience += 1
            if patience >= args.early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"\n{'=' * 60}\n  测试集评估\n{'=' * 60}")
    if os.path.exists(best_ckpt_path):
        try:
            best_ckpt = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(best_ckpt["model_state_dict"], strict=False)
        except Exception as exc:
            print(f"  ⚠ best checkpoint 回读失败: {exc}")
            if best_state_dict_cpu is not None:
                print("  ↳ 使用内存中的 best state 继续测试")
                model.load_state_dict(best_state_dict_cpu, strict=False)
            else:
                print("  ↳ 无可用 best state，使用当前模型继续测试")
    test_result = validate(model, test_loader, text_queries, label_mappings, device, primary_mode=primary_eval_mode, report_both=True)
    test_primary = test_result["primary"]
    test_retrieval = test_result["retrieval"]
    test_head = test_result["head"]
    test_prefix = "ret" if test_result["primary_mode"] == "retrieval" else "head"
    print(f"{test_prefix}_l0={test_primary['level0']['top1']:.1f}%  "
          f"{test_prefix}_fam={test_primary['family']['top1']:.1f}%  "
          f"{test_prefix}_gen={test_primary['genus']['top1']:.1f}%  "
          f"{test_prefix}_sp={test_primary['species']['top1']:.1f}%")
    if test_retrieval is not None and test_head is not None:
        print(f"  retrieval: l0={test_retrieval['level0']['top1']:.1f}%  "
              f"fam={test_retrieval['family']['top1']:.1f}%  gen={test_retrieval['genus']['top1']:.1f}%  "
              f"sp={test_retrieval['species']['top1']:.1f}%")
        print(f"  head:      l0={test_head['level0']['top1']:.1f}%  "
              f"fam={test_head['family']['top1']:.1f}%  gen={test_head['genus']['top1']:.1f}%  "
              f"sp={test_head['species']['top1']:.1f}%")

    ablation_flags = {
        "no_hce": bool(args.no_hce),
        "no_sup": bool(args.no_sup),
        "no_cons": bool(args.no_cons),
        "no_indices": bool(args.no_indices),
        "no_text_contrastive": bool(args.no_text_contrastive),
        "no_spatial_mixer": bool(getattr(args, "no_spatial_mixer", False)),
        "no_decur_aux": bool(getattr(args, "no_decur_aux", False)),
        "no_learned_resizer": bool(getattr(args, "no_learned_resizer", False)),
        "use_graph_prior": bool(getattr(args, "use_graph_prior", False)),
        "only_decur": bool(getattr(args, "only_decur", False)),
        "no_geo_augment": bool(args.no_geo_augment),
    }
    model_stats = {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_ratio": round(trainable / total * 100.0, 4) if total > 0 else 0.0,
    }
    result = {
        "timestamp": timestamp,
        "exp_tag": exp_tag,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "history": history,
        "test_result": test_result,
        "model_stats": model_stats,
        "parameter_breakdown": parameter_breakdown,
        "ablation_flags": ablation_flags,
        "label_metadata": label_metadata,
        "label_mappings": label_metadata["label_mappings"],
        "text_queries": label_metadata["text_queries"],
        "idx_to_label": label_metadata["idx_to_label"],
        "label_to_idx": label_metadata["label_to_idx"],
        "class_order": label_metadata["class_order"],
        "num_classes": label_metadata["num_classes"],
        "args": vars(args),
    }
    with open(os.path.join(log_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    best_entry = history[best_epoch - 1] if best_epoch <= len(history) else history[-1]
    best_val_result = best_entry["val_result"]
    best_val = best_val_result["primary"]
    test_val = test_result["primary"]
    summary_lines = [
        f"# 训练结果 — {exp_name}",
        "",
        f"- **时间**: {timestamp}",
        f"- **实验标签**: {exp_tag}",
        f"- **模型**: {summary_model_name} ({mode_name})",
        f"- **最佳 epoch**: {best_epoch}",
        f"- **最优主指标**: `{best_val_result['primary_mode']}`",
        f"- **最优指标** (species Top-1): **{best_metric:.2f}%**",
        f"- **参数量**: total `{total:,}` / trainable `{trainable:,}` / trainable_ratio `{trainable / total * 100.0:.2f}%`",
        "",
        "## 最优 Epoch 主验证指标",
        "",
        "| 层级 | Top-1 | Top-5 | 样本数 |",
        "|------|-------|-------|--------|",
    ]
    for level in ["level0", "family", "genus", "species"]:
        m = best_val[level]
        summary_lines.append(f"| {level} | {m['top1']:.2f}% | {m['top5']:.2f}% | {m['total']} |")
    if parameter_breakdown:
        summary_lines += [
            "",
            "## 模块参数量",
            "",
            "| 模块 | Total | Trainable | Trainable Ratio |",
            "|------|------:|----------:|----------------:|",
        ]
        for name, info in parameter_breakdown.items():
            summary_lines.append(
                f"| {name} | {int(info.get('total', 0)):,} | "
                f"{int(info.get('trainable', 0)):,} | {float(info.get('trainable_ratio', 0.0)):.2f}% |"
            )
    summary_lines += [
        "",
        "## 测试集主指标",
        "",
        "| 层级 | Top-1 | Top-5 | 样本数 |",
        "|------|-------|-------|--------|",
    ]
    for level in ["level0", "family", "genus", "species"]:
        m = test_val[level]
        summary_lines.append(f"| {level} | {m['top1']:.2f}% | {m['top5']:.2f}% | {m['total']} |")
    if test_retrieval is not None:
        summary_lines += ["", "## Test Retrieval Metrics", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
        for level in ["level0", "family", "genus", "species"]:
            m = test_retrieval[level]
            summary_lines.append(f"| {level} | {m['top1']:.2f}% | {m['top5']:.2f}% | {m['total']} |")
    if test_head is not None:
        summary_lines += ["", "## Test Head Metrics", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
        for level in ["level0", "family", "genus", "species"]:
            m = test_head[level]
            summary_lines.append(f"| {level} | {m['top1']:.2f}% | {m['top5']:.2f}% | {m['total']} |")
    summary_lines += [
        "",
        "## 训练参数",
        "",
        "### 消融开关",
        "",
        f"- **no_hce**: {ablation_flags['no_hce']}",
        f"- **no_sup**: {ablation_flags['no_sup']}",
        f"- **no_cons**: {ablation_flags['no_cons']}",
        f"- **no_indices**: {ablation_flags['no_indices']}",
        f"- **no_text_contrastive**: {ablation_flags['no_text_contrastive']}",
        f"- **no_spatial_mixer**: {ablation_flags['no_spatial_mixer']}",
        f"- **no_decur_aux**: {ablation_flags['no_decur_aux']}",
        f"- **no_learned_resizer**: {ablation_flags['no_learned_resizer']}",
        f"- **use_graph_prior**: {ablation_flags['use_graph_prior']}",
        f"- **only_decur**: {ablation_flags['only_decur']}",
        f"- **no_geo_augment**: {ablation_flags['no_geo_augment']}",
        "",
        "### 结构与超参数",
        "",
        f"- **decur_checkpoint_path**: {args.decur_checkpoint_path}",
        f"- **decur_train_mode**: {args.decur_train_mode}",
        f"- **decur_resize_to**: {args.decur_resize_to}",
        f"- **decur_lora_r**: {getattr(args, 'decur_lora_r', '')}",
        f"- **decur_lora_alpha**: {getattr(args, 'decur_lora_alpha', '')}",
        f"- **decur_lora_dropout**: {getattr(args, 'decur_lora_dropout', '')}",
        f"- **decur_lora_scope**: {getattr(args, 'decur_lora_scope', '')}",
        f"- **use_center_pool**: {bool(getattr(args, 'use_center_pool', True))}",
        f"- **center_pool_strength**: {getattr(args, 'center_pool_strength', '')}",
        f"- **use_center_input_prior**: {bool(getattr(args, 'use_center_input_prior', True))}",
        f"- **center_input_strength**: {getattr(args, 'center_input_strength', '')}",
        f"- **feature_dim**: {args.feature_dim}",
        f"- **pixel_embed_dim**: {args.pixel_embed_dim}",
        f"- **spatial_hidden_dim**: {getattr(args, 'spatial_hidden_dim', 128)}",
        f"- **spatial_alpha_init**: {getattr(args, 'spatial_alpha_init', 0.30)}",
        f"- **spectral_alpha_init**: {getattr(args, 'spectral_alpha_init', getattr(args, 'decur_alpha_init', 0.30))}",
        f"- **w_clip**: {args.w_clip}",
        f"- **w_hce**: {args.w_hce}",
        f"- **w_sup**: {args.w_sup}",
        f"- **w_cons**: {args.w_cons}",
        f"- **epochs**: {args.epochs}",
        f"- **batch_size**: {args.batch_size}",
        f"- **lr**: {args.lr}",
        f"- **head_lr**: {getattr(args, 'head_lr', '')}",
        f"- **backbone_lr**: {getattr(args, 'backbone_lr', '')}",
        f"- **weight_decay**: {args.weight_decay}",
        f"- **warmup_epochs**: {args.warmup_epochs}",
        f"- **early_stopping_patience**: {args.early_stopping_patience}",
        f"- **grad_accum_steps**: {args.grad_accum_steps}",
        f"- **grad_clip_norm**: {args.grad_clip_norm}",
        f"- **ema_decay**: {args.ema_decay}",
        f"- **seed**: {args.seed}",
        "",
        "## 路径",
        "",
        f"- Checkpoint: `{best_ckpt_path}`",
        f"- 日志: `{log_dir}/metrics.json`",
    ]
    summary_content = "\n".join(summary_lines) + "\n"
    with open(os.path.join(log_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_content)
    with open(os.path.join(ckpt_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_content)

    print(f"\n完成。最佳 epoch={best_epoch}, species={best_metric:.2f}%")
    print(f"  实验标签: {exp_tag}")
    print(f"  Checkpoint: {best_ckpt_path}")
    print(f"  日志: {log_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="ForestCLIP MSI V7 训练")
    p.add_argument("--train_csv", default=DEFAULT_TRAIN_CSV)
    p.add_argument("--val_csv", default=DEFAULT_VAL_CSV)
    p.add_argument("--test_csv", default=DEFAULT_TEST_CSV)
    p.add_argument("--image_root", default=DEFAULT_IMAGE_ROOT)
    p.add_argument("--label_root", default=DEFAULT_LABEL_ROOT)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_epochs", type=int, default=8)
    p.add_argument("--early_stopping_patience", type=int, default=16)
    p.add_argument("--plateau_patience", type=int, default=5,
                   help="ReduceLROnPlateau patience (epochs without improvement before lr decay)")
    p.add_argument("--consistency_warmup_epochs", type=int, default=20)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--mixed_precision", action="store_true", default=True)
    p.add_argument("--feature_dim", type=int, default=512)
    p.add_argument("--pixel_embed_dim", type=int, default=256)
    p.add_argument("--spatial_hidden_dim", type=int, default=128)
    p.add_argument("--spatial_alpha_init", type=float, default=0.35)
    p.add_argument("--decur_alpha_init", type=float, default=0.20)
    p.add_argument("--perceiver_queries", type=int, default=4)
    p.add_argument("--perceiver_layers", type=int, default=2)
    p.add_argument("--perceiver_heads", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--w_clip", type=float, default=0.0)
    p.add_argument("--w_hce", type=float, default=1.0)
    p.add_argument("--w_sup", type=float, default=0.5)
    p.add_argument("--w_cons", type=float, default=0.0)
    p.add_argument("--band_dropout", type=float, default=0.02)
    p.add_argument("--index_dropout", type=float, default=0.01)
    p.add_argument("--spectral_noise_std", type=float, default=0.002)
    p.add_argument("--geo_augment_prob", type=float, default=0.2)
    p.add_argument("--brightness_min", type=float, default=0.95)
    p.add_argument("--brightness_max", type=float, default=1.05)
    p.add_argument("--contrast_min", type=float, default=0.98)
    p.add_argument("--contrast_max", type=float, default=1.02)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--no_spatial_mixer", action="store_true")
    p.add_argument("--no_indices", action="store_true")
    p.add_argument("--no_multiscale", action="store_true")
    p.add_argument("--no_geo_augment", action="store_true")
    p.add_argument("--no_text_contrastive", dest="no_text_contrastive", action="store_true")
    p.add_argument("--text_contrastive", dest="no_text_contrastive", action="store_false")
    p.add_argument("--no_hce", action="store_true")
    p.add_argument("--no_sup", action="store_true")
    p.add_argument("--no_cons", action="store_true")
    p.add_argument("--eval_mode", choices=["auto", "retrieval", "head"], default="head")
    p.add_argument("--checkpoint_path", default=DEFAULT_CHECKPOINT)
    p.add_argument("--clip_model_name", default=DEFAULT_CLIP_MODEL)
    p.add_argument("--local_files_only", action="store_true", default=True)
    p.add_argument("--checkpoint_root", default=None)
    p.add_argument("--experiment_root", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--decur_checkpoint_path", default=DEFAULT_DECUR_MSI_CKPT)
    p.add_argument("--decur_train_mode", choices=["frozen", "layer4", "layer3", "full"], default="layer4")
    p.add_argument("--decur_resize_to", type=int, default=224)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)
    p.set_defaults(no_text_contrastive=True)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
