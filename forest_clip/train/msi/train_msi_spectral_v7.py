from __future__ import annotations

import argparse
import json
from pathlib import Path

from forest_clip.model.msi.msi_spectral_set_encoder_v7 import DEFAULT_DECUR_MSI_CKPT  # noqa: E402
from forest_clip.train.msi import msi_training_core as msi_core  # noqa: E402


DEFAULT_CKPT_ROOT = "artifacts/checkpoints/forestclip_msi/spectralsetv7_50species"
DEFAULT_EXP_ROOT = "outputs/experiments/forestclip/msi_spectralsetv7_50species"


def _rewrite_v7_summary(args) -> None:
    exp_root = Path(args.experiment_root)
    ckpt_root = Path(args.checkpoint_root)
    matches = sorted(exp_root.glob(f"*_{args.exp_tag_override}"))
    if not matches:
        return
    run_dir = matches[-1]
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    run_name = run_dir.name
    ckpt_dir = ckpt_root / run_name
    metrics["model_family"] = "ForestMSISpectralSetEncoderV7"
    metrics["design_note"] = (
        "Spectral-main MSI encoder with DeCUR RN50-MS Conv-LoRA auxiliary branch; "
        "v7 keeps HCE-only supervision and removes graph prior, text contrastive loss, "
        "hard center priors and learned upsampling from the official path."
    )
    metrics["ablation_flags"] = {
        "decur_train_mode": args.decur_train_mode,
        "decur_lora_r": args.decur_lora_r,
        "decur_lora_alpha": args.decur_lora_alpha,
        "decur_lora_scope": args.decur_lora_scope,
        "only_decur": bool(args.only_decur),
        "no_decur_aux": bool(args.no_decur_aux),
    }
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    history = metrics.get("history", [])
    best_epoch = int(metrics.get("best_epoch", 0) or 0)
    best_val_result = {}
    if history and best_epoch > 0 and best_epoch <= len(history):
        best_val_result = history[best_epoch - 1].get("val_result", {})
    elif history:
        best_val_result = history[-1].get("val_result", {})

    test_result = metrics.get("test_result", {})
    primary_mode = (best_val_result.get("primary_mode") or test_result.get("primary_mode") or "head")
    val_primary = best_val_result.get("primary", {})
    val_retrieval = best_val_result.get("retrieval")
    val_head = best_val_result.get("head")
    test_primary = test_result.get("primary", {})
    test_retrieval = test_result.get("retrieval")
    test_head = test_result.get("head")
    model_stats = metrics.get("model_stats", {})
    param_breakdown = metrics.get("parameter_breakdown", {})

    lines = [
        "# ForestMSISpectralSetEncoderV7",
        "",
        f"- run: `{run_name}`",
        f"- model_family: `{metrics.get('model_family', 'ForestMSISpectralSetEncoderV7')}`",
        f"- best_epoch: `{best_epoch}`",
        f"- primary_mode: `{primary_mode}`",
        f"- best_species_top1: `{metrics.get('best_metric', 0):.2f}%`",
        f"- 参数量: total `{model_stats.get('total_params', 0):,}` / trainable `{model_stats.get('trainable_params', 0):,}` / trainable_ratio `{model_stats.get('trainable_ratio', 0):.2f}%`",
        "",
        "## 设计说明",
        "",
        metrics["design_note"],
        "",
        "## 验证集主指标",
        "",
        "| 层级 | Top-1 | Top-5 | 样本数 |",
        "|------|-------|-------|--------|",
    ]
    for level in ["level0", "family", "genus", "species"]:
        m = val_primary.get(level, {})
        lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")

    if val_retrieval is not None:
        lines += ["", "## 验证集 Retrieval Metrics", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
        for level in ["level0", "family", "genus", "species"]:
            m = val_retrieval.get(level, {})
            lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")

    if val_head is not None:
        lines += ["", "## 验证集 Head Metrics", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
        for level in ["level0", "family", "genus", "species"]:
            m = val_head.get(level, {})
            lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")

    lines += ["", "## 测试集主指标", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
    for level in ["level0", "family", "genus", "species"]:
        m = test_primary.get(level, {})
        lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")

    if test_retrieval is not None:
        lines += ["", "## 测试集 Retrieval Metrics", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
        for level in ["level0", "family", "genus", "species"]:
            m = test_retrieval.get(level, {})
            lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")

    if test_head is not None:
        lines += ["", "## 测试集 Head Metrics", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
        for level in ["level0", "family", "genus", "species"]:
            m = test_head.get(level, {})
            lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")

    if param_breakdown:
        lines += [
            "",
            "## 模块参数量",
            "",
            "| 模块 | Total | Trainable | Trainable Ratio |",
            "|------|------:|----------:|----------------:|",
        ]
        for name, info in param_breakdown.items():
            lines.append(
                f"| {name} | {int(info.get('total', 0)):,} | {int(info.get('trainable', 0)):,} | {float(info.get('trainable_ratio', 0.0)):.2f}% |"
            )

    lines += ["", "## 参数", ""]
    for key, val in vars(args).items():
        lines.append(f"- `{key}`: `{val}`")

    summary_text = "\n".join(lines) + "\n"
    for summary_path in [run_dir / "summary.md", ckpt_dir / "summary.md"]:
        summary_path.write_text(summary_text, encoding="utf-8")


def train(args) -> None:
    args.no_spatial_mixer = True
    args.no_text_contrastive = True
    args.no_hce = False
    args.no_sup = True
    args.no_cons = True
    args.use_center_pool = False
    args.use_center_input_prior = False
    args.use_center_token_dropout = False
    args.center_pool_strength = 0.0
    args.center_input_strength = 0.0
    args.center_token_dropout = 0.0
    args.eval_mode = "head"
    args.w_clip = 0.0
    args.w_hce = 1.0
    args.w_sup = 0.0
    args.w_cons = 0.0
    args.consistency_warmup_epochs = 0
    args.model_log_prefix = "v7"

    branch_tag = "only_decur" if args.only_decur else ("no_decur" if args.no_decur_aux else "spectral_main_decur_aux")
    if args.no_decur_aux:
        args.component_desc = "PixelSpectralEncoder(main) + PerceiverPooling + HCE-only; DeCUR auxiliary branch disabled."
    else:
        args.component_desc = (
            "PixelSpectralEncoder(main) + DeCUR RN50-MS(aux, bicubic resize224, Conv-LoRA layer3+layer4) "
            "+ gated spectral-main residual fusion + HCE-only"
        )
    args.summary_model_name = "ForestMSISpectralSetEncoderV7"
    default_exp_tag = (
        f"no_sup_no_cons_no_textcon_no_spatial_decur{args.decur_train_mode}_"
        f"lora{args.decur_lora_r}_{args.decur_lora_scope}_{branch_tag}_no_centerprior"
    )
    args.exp_tag_override = args.exp_tag or default_exp_tag

    msi_core.DEFAULT_CKPT_ROOT = DEFAULT_CKPT_ROOT
    msi_core.DEFAULT_EXP_ROOT = DEFAULT_EXP_ROOT
    msi_core.train(args)
    _rewrite_v7_summary(args)


def parse_args():
    p = argparse.ArgumentParser(description="ForestCLIP MSI v7")
    p.add_argument("--train_csv", default=msi_core.DEFAULT_TRAIN_CSV)
    p.add_argument("--val_csv", default=msi_core.DEFAULT_VAL_CSV)
    p.add_argument("--test_csv", default=msi_core.DEFAULT_TEST_CSV)
    p.add_argument("--image_root", default=msi_core.DEFAULT_IMAGE_ROOT)
    p.add_argument("--label_root", default=msi_core.DEFAULT_LABEL_ROOT)
    p.add_argument("--checkpoint_root", default=DEFAULT_CKPT_ROOT)
    p.add_argument("--experiment_root", default=DEFAULT_EXP_ROOT)
    p.add_argument("--checkpoint_path", default=msi_core.DEFAULT_CHECKPOINT)
    p.add_argument("--clip_model_name", default=msi_core.DEFAULT_CLIP_MODEL)
    p.add_argument("--decur_checkpoint_path", default=DEFAULT_DECUR_MSI_CKPT)
    p.add_argument("--exp_tag", default="", help="Formal run tag used as the directory suffix.")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.8e-4)
    p.add_argument("--head_lr", type=float, default=3.5e-4)
    p.add_argument("--backbone_lr", type=float, default=1.5e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--early_stopping_patience", type=int, default=15)
    p.add_argument("--plateau_patience", type=int, default=5,
                   help="ReduceLROnPlateau patience")
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--mixed_precision", action="store_true", default=True)
    p.add_argument("--label_smoothing", type=float, default=0.05)

    p.add_argument("--feature_dim", type=int, default=512)
    p.add_argument("--pixel_embed_dim", type=int, default=256)
    p.add_argument("--spatial_hidden_dim", type=int, default=128)
    p.add_argument("--spatial_alpha_init", type=float, default=0.0)
    p.add_argument("--decur_alpha_init", type=float, default=0.20)
    p.add_argument("--decur_alpha_max", type=float, default=0.35)
    p.add_argument("--spectral_alpha_init", type=float, default=0.20)
    p.add_argument("--perceiver_queries", type=int, default=4)
    p.add_argument("--perceiver_layers", type=int, default=2)
    p.add_argument("--perceiver_heads", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--dropout", type=float, default=0.05)

    p.add_argument("--band_dropout", type=float, default=0.02)
    p.add_argument("--index_dropout", type=float, default=0.01)
    p.add_argument("--spectral_noise_std", type=float, default=0.002)
    p.add_argument("--geo_augment_prob", type=float, default=0.2)
    p.add_argument("--brightness_min", type=float, default=0.95)
    p.add_argument("--brightness_max", type=float, default=1.05)
    p.add_argument("--contrast_min", type=float, default=0.98)
    p.add_argument("--contrast_max", type=float, default=1.02)
    p.add_argument("--no_indices", action="store_true")
    p.add_argument("--no_multiscale", action="store_true")
    p.add_argument("--no_geo_augment", action="store_true")

    p.add_argument("--decur_train_mode", choices=["frozen", "lora", "layer4", "layer3", "full"], default="lora")
    p.add_argument("--decur_resize_to", type=int, default=224)
    p.add_argument("--decur_lora_r", type=int, default=4)
    p.add_argument("--decur_lora_alpha", type=float, default=8.0)
    p.add_argument("--decur_lora_dropout", type=float, default=0.05)
    p.add_argument("--decur_lora_scope", choices=["layer4", "layer3_layer4", "all"], default="layer3_layer4")
    p.add_argument("--only_decur", action="store_true")
    p.add_argument("--no_decur_aux", action="store_true")

    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)
    p.add_argument("--local_files_only", action="store_true", default=True)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
