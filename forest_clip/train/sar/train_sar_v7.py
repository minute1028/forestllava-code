from __future__ import annotations

import json
import os
from pathlib import Path

from forest_clip.model.sar.sar_encoder_v7 import DEFAULT_EFFB0_SAR_CKPT, ForestCLIPSAREncoderV7  # noqa: E402
from forest_clip.train.sar import sar_training_core as sar_msi_utils  # noqa: E402


DEFAULT_CKPT_ROOT = "artifacts/checkpoints/forestclip_sar/sar_v7_50species"
DEFAULT_EXP_ROOT = "outputs/experiments/forestclip/sar_v7_50species"


def _rewrite_summary(args, run_dir: str, ckpt_dir: str) -> None:
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(metrics_path):
        return
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    flags = {
        "speckle_norm": not args.no_speckle_norm,
        "learned_resize": bool(args.learned_resize),
        "effb0_baseline_init": bool(getattr(args, "init_from_effb0_baseline", None)),
    }
    flags["random_effb0_init"] = bool(getattr(args, "random_effb0_init", False))
    metrics["ablation_flags"] = flags
    metrics["model_family"] = "ForestCLIPSAREncoderV7"
    metrics["design_note"] = (
        "EfficientNet-B0-2ch full fine-tuning aligned with the strongest SAR baseline: "
        "ImageNet stem channel reuse, SAR dB clip [-25,5] -> [0,1], stable bicubic resize, "
        "warm-start from the strongest SAR EffNet-B0 checkpoint when available, "
        "no default dropout, no CLIP/SupCon/consistency/SAR-prior/center-drop modules."
    )
    if flags["random_effb0_init"]:
        metrics["design_note"] = "Random EfficientNet-B0 including the two-channel stem. No SAR warm start."
    elif not flags["effb0_baseline_init"] and not (args.use_simple_cnn or args.use_decur_sar):
        metrics["design_note"] = "ImageNet B0 with first two stem channels. No SAR warm start."
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    model_stats = metrics.get("model_stats", {})
    data = metrics.get("data", {})
    config = metrics.get("config", {})
    val_metrics = metrics.get("val_metrics", {})
    test_metrics = metrics.get("test_metrics", {})
    param_breakdown = metrics.get("parameter_breakdown", {})

    lines = [
        "# SAR v7 Results",
        "",
        f"- Time: `{metrics.get('timestamp', '')}`  run_name: `{metrics.get('run_name', '')}`",
        "- Model: `ForestCLIPSAREncoderV7`",
        "- Backbone: `EfficientNet-B0-2ch`",
        f"- Params: total `{model_stats.get('total_params', 0):,}` / trainable `{model_stats.get('trainable_params', 0):,}` / trainable_ratio `{model_stats.get('trainable_ratio', 0):.2f}%`",
        f"- train:{data.get('train', 0)} val:{data.get('val', 0)} test:{data.get('test', 0)}",
        f"- best_val_species: {metrics.get('best_val_species', 0):.2f}% @ {metrics.get('best_epoch', 0)}",
        f"- resize_to: {config.get('resize_to', args.resize_to)}",
        "",
        "## Best Val",
        "",
        "| Level | Top-1 | Top-5 | 样本数 |",
        "|------|-------|-------|--------|",
    ]
    for level in sar_msi_utils.MODEL_LEVELS:
        m = val_metrics.get(level, {})
        lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")
    lines += ["", "## Test", "", "| Level | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
    for level in sar_msi_utils.MODEL_LEVELS:
        m = test_metrics.get(level, {})
        lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")
    lines += [
        "",
        "## Module Parameters",
        "",
        "| Module | Total | Trainable | Trainable Ratio |",
        "|------|------:|----------:|----------------:|",
    ]
    for name, info in param_breakdown.items():
        lines.append(
            f"| {name} | {int(info.get('total', 0)):,} | "
            f"{int(info.get('trainable', 0)):,} | {float(info.get('trainable_ratio', 0.0)):.2f}% |"
        )
    lines += [
        "",
        "## Ablation And Training Args",
        "",
        f"- speckle_norm: {flags['speckle_norm']}",
        f"- learned_resize: {flags['learned_resize']}",
        f"- effb0_baseline_init: {flags['effb0_baseline_init']}",
        f"- init_from_effb0_baseline: {getattr(args, 'init_from_effb0_baseline', None)}",
        f"- epochs: {args.epochs}",
        f"- batch_size: {args.batch_size}",
        f"- lr: {args.lr}",
        f"- head_lr: {args.head_lr}",
        f"- backbone_lr: {args.backbone_lr}",
        f"- weight_decay: {args.weight_decay}",
        f"- warmup_epochs: {args.warmup_epochs}",
        f"- early_stopping_patience: {args.early_stopping_patience}",
        f"- resize_to: {args.resize_to}",
    ]
    for out_dir in (run_dir, ckpt_dir):
        with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def train(args) -> None:
    if getattr(args, "max_train_samples", None) is not None:
        args.max_samples = args.max_train_samples
    if args.use_simple_cnn:
        backbone_tag = "simplecnn"
    elif args.use_decur_sar:
        backbone_tag = "decur_sar"
    else:
        backbone_tag = "effb0"
    args.exp_tag_override = "_".join(
        [
            backbone_tag,
            "speckle" if not args.no_speckle_norm else "no_speckle",
            "no_prior",
            "no_centerdrop",
            "bicubic" if not args.learned_resize else "learned_resize",
            "no_clip",
        ]
    )
    args.summary_title = "SAR v7 Results"
    args.log_title = "SAR v7 Training"
    args.ckpt_root = args.ckpt_root or DEFAULT_CKPT_ROOT
    args.exp_root = args.exp_root or DEFAULT_EXP_ROOT

    args.use_clip = False
    args.no_sup = True
    args.no_cons = True
    args.w_clip = 0.0
    args.w_sup = 0.0
    args.w_cons = 0.0
    args.no_sar_prior = True
    args.uniform_prior_stats = False
    args.no_center_spatial_dropout = True
    args.center_spatial_dropout = 0.0
    args.no_pfr = True
    args.no_srgp = True
    args.no_msta = True
    args.no_raw_stats = True
    args.stage1_epochs = 0
    args.stage2_epochs = 0
    if getattr(args, "no_effb0_baseline_init", False):
        args.init_from_effb0_baseline = None
    elif not getattr(args, "init_from_effb0_baseline", None):
        args.init_from_effb0_baseline = DEFAULT_EFFB0_SAR_CKPT

    from functools import partial
    sar_msi_utils.ModelClass = partial(
        ForestCLIPSAREncoderV7, random_effb0_init=getattr(args, "random_effb0_init", False)
    )
    sar_msi_utils.DEFAULT_CKPT_ROOT = DEFAULT_CKPT_ROOT
    sar_msi_utils.DEFAULT_EXP_ROOT = DEFAULT_EXP_ROOT
    sar_msi_utils.main_with_args(args)

    run_name = None
    if os.path.isdir(args.exp_root):
        matches = sorted(Path(args.exp_root).glob(f"*_{args.exp_tag_override}"))
        if matches:
            run_name = matches[-1].name
    if run_name:
        metrics_path = os.path.join(args.exp_root, run_name, "metrics.json")
        ckpt_path = os.path.join(args.ckpt_root, run_name, "best_model.pth")
        if os.path.exists(metrics_path) and os.path.exists(ckpt_path):
            import torch

            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            nc = metrics.get("data", {}).get("num_classes", {})
            model = ForestCLIPSAREncoderV7(
                random_effb0_init=getattr(args, "random_effb0_init", False),
                num_level0=nc.get("level0", 4),
                num_family=nc.get("family", 25),
                num_genus=nc.get("genus", 30),
                num_species=nc.get("species", 50),
                use_text_contrastive=False,
                resize_to=args.resize_to,
                use_learned_resize=args.learned_resize,
                use_speckle_norm=not args.no_speckle_norm,
                use_sar_prior=False,
                center_weighted_prior=True,
                use_center_spatial_dropout=False,
                use_simple_cnn=getattr(args, "use_simple_cnn", False),
                use_decur_sar=getattr(args, "use_decur_sar", False),
                center_spatial_dropout=0.0,
                init_from_effb0_baseline=getattr(args, "init_from_effb0_baseline", None),
            )
            state = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(state["model_state_dict"], strict=True)
            metrics["parameter_breakdown"] = model.parameter_breakdown()
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, default=str)
        _rewrite_summary(args, os.path.join(args.exp_root, run_name), os.path.join(args.ckpt_root, run_name))


def parse_args():
    p = sar_msi_utils.build_parser()
    p.description = "SAR v7 train"
    p.set_defaults(
        ckpt_root=DEFAULT_CKPT_ROOT,
        exp_root=DEFAULT_EXP_ROOT,
        epochs=20,
        batch_size=64,
        lr=3e-4,
        head_lr=5e-4,
        backbone_lr=3e-4,
        warmup_epochs=3,
        early_stopping_patience=8,
        plateau_patience=4,
        dropout=0.0,
        weight_decay=0.05,
        w_clip=0.0,
        w_sup=0.0,
        w_cons=0.0,
        no_sar_prior=True,
        no_center_spatial_dropout=True,
        center_spatial_dropout=0.0,
        stage1_epochs=0,
        stage2_epochs=0,
    )
    p.add_argument("--learned_resize", action="store_true", help="Use learned resize instead of stable bicubic resize")
    p.add_argument("--no_speckle_norm", action="store_true", help="Disable SpeckleAwareInputNorm")
    p.add_argument("--use_simple_cnn", action="store_true", help="Use SimpleSAREncoder (no upsampling, native 6x6)")
    p.add_argument("--use_decur_sar", action="store_true", help="Use DeCUR-SAR pretrained backbone + LoRA")
    p.add_argument(
        "--init_from_effb0_baseline",
        default=DEFAULT_EFFB0_SAR_CKPT,
        help="Warm-start EffNet-B0 SAR path from the strongest baseline checkpoint.",
    )
    p.add_argument(
        "--no_effb0_baseline_init",
        action="store_true",
        help="Disable EffNet-B0 SAR baseline warm-start; useful only for initialization ablation.",
    )
    p.add_argument("--random_effb0_init", action="store_true")
    p.add_argument("--max_train_samples", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
