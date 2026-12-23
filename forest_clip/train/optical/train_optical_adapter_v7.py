from __future__ import annotations

import json
import os
from pathlib import Path

from forest_clip.model.optical.optical_clip_adapter_v7 import ForestOpticalCLIPAdapterV7  # noqa: E402
from forest_clip.model.optical.optical_convnext_nir_encoder import (  # noqa: E402
    DEFAULT_CONVNEXT_TINY_CKPT,
    ForestOpticalConvNeXtNIR,
)
from forest_clip.model.optical.optical_dinov3_nir_encoder import (  # noqa: E402
    DEFAULT_DINOV3_VITL16_DIR,
    DINOV3_MODEL_NAMES,
    ForestOpticalDINOv3NIR,
)
from forest_clip.train.optical import optical_training_core as optical_core  # noqa: E402


DEFAULT_CKPT_ROOT = "artifacts/checkpoints/forestclip_optical/adapter_v7_50species"
DEFAULT_EXP_ROOT = "outputs/experiments/forestclip/optical_adapter_v7_50species"


def _rewrite_summary(args, run_dir: str, ckpt_dir: str) -> None:
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(metrics_path):
        return
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    flags = {
        "optical_backbone": args.optical_backbone,
        "no_nir": bool(args.no_nir),
        "use_spectral_aux": bool(not args.no_spectral_aux and not args.no_nir),
        "nir_fusion_mode": str(args.nir_fusion_mode),
        "use_nir_indices": bool(args.use_nir_indices),
        "rgb_anchor_weight": float(args.rgb_anchor_weight),
        "unfreeze_blocks": int(args.unfreeze_blocks),
        "convnext_train_mode": getattr(args, "convnext_train_mode", ""),
        "convnext_variant": getattr(args, "convnext_variant", ""),
        "spectral_alpha_init": float(args.spectral_alpha_init),
        "spectral_alpha_max": float(args.spectral_alpha_max),
    }
    metrics["ablation_flags"] = flags
    if args.optical_backbone == "convnext_nir":
        metrics["model_family"] = "ForestOpticalConvNeXtNIR"
        metrics["design_note"] = (
            "ConvNeXt visual-only ImageNet pretrained RGB branch + NIR 1ch CNN structural encoder "
            "@ native resolution + gate-driven RGB-NIR fusion. This is a non-text-pretrained optical "
            "backbone ablation; RemoteCLIP-NIR remains the main ViT optical route."
        )
    elif args.optical_backbone == "dinov3_nir":
        metrics["model_family"] = "ForestOpticalDINOv3NIR"
        metrics["design_note"] = (
            "DINOv3 visual-only ViT RGB branch + NIR spectral residual branch @ native resolution. "
            "NIR is kept as a weak bounded residual over the RGB satellite-pretrained anchor, which "
            "is the V2 route for testing whether true NIR adds vegetation-specific evidence."
        )
    else:
        metrics["model_family"] = "ForestOpticalCLIPAdapterV7"
        metrics["design_note"] = (
            "RemoteCLIP ViT-L/14 RGB 3ch spatial main (pure pretrained weights, no conv1 expansion) + "
            "NIR 1ch CNN structural encoder @ native resolution + gate-driven RGB-NIR fusion. "
            "Two branches consume disjoint channel subsets (RGB vs NIR)."
        )
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    model_stats = metrics.get("model_stats", {})
    data = metrics.get("data", {})
    val_metrics = metrics.get("val_metrics", {})
    test_metrics = metrics.get("test_metrics", {})
    param_breakdown = metrics.get("parameter_breakdown", {})
    if args.optical_backbone == "convnext_nir":
        mode = getattr(args, "convnext_train_mode", "last2_stages")
        model_line = f"`ForestOpticalConvNeXtNIR` ({args.convnext_variant} + NIR CNN aux)"
    elif args.optical_backbone == "dinov3_nir":
        mode = getattr(args, "dinov3_train_mode", "lora")
        model_line = f"`ForestOpticalDINOv3NIR` ({args.dinov3_model_name} + NIR CNN aux)"
    else:
        mode = "lora" if args.unfreeze_blocks <= 0 else f"ft_last{args.unfreeze_blocks}"
        model_line = "`ForestOpticalCLIPAdapterV7` (RGB ViT-L main + NIR CNN aux)"

    lines = [
        "# Optical v7 训练结果",
        "",
        f"- 时间: `{metrics.get('timestamp', '')}`  seed: `{args.seed}`",
        f"- run_name: `{metrics.get('config', {}).get('exp_tag_override', '')}`",
        f"- 模型: {model_line}",
        f"- optical_backbone: `{args.optical_backbone}`",
        f"- 训练模式: `{mode}`",
        f"- nir_aux: {flags['use_spectral_aux']}  no_nir: {flags['no_nir']}",
        f"- NIR α: init={flags['spectral_alpha_init']} max={flags['spectral_alpha_max']}",
        f"- NIR fusion: mode={flags['nir_fusion_mode']} indices={flags['use_nir_indices']} rgb_anchor_weight={flags['rgb_anchor_weight']}",
        f"- 参数量: total `{model_stats.get('total_params', 0):,}` / trainable `{model_stats.get('trainable_params', 0):,}` / trainable_ratio `{model_stats.get('trainable_ratio', 0):.2f}%`",
        (
            f"- ConvNeXt: variant={args.convnext_variant} checkpoint={args.convnext_checkpoint}"
            if args.optical_backbone == "convnext_nir"
            else (
                f"- DINOv3: model={args.dinov3_model_name} checkpoint={args.dinov3_checkpoint} "
                f"train_mode={args.dinov3_train_mode}"
                if args.optical_backbone == "dinov3_nir"
                else f"- LoRA: r={args.lora_r} alpha={args.lora_alpha}"
            )
        ),
        f"- train: {data.get('train', 0)}  val: {data.get('val', 0)}  test: {data.get('test', 0)}",
        f"- best_val_species: {metrics.get('best_val_species', 0):.2f}% @ epoch {metrics.get('best_epoch', 0)}",
        "",
        "## 最优 Epoch 验证指标",
        "",
        "| 层级 | Top-1 | Top-5 | 样本数 |",
        "|------|-------|-------|--------|",
    ]
    for level in optical_core.MODEL_LEVELS:
        m = val_metrics.get(level, {})
        lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")
    lines += ["", "## 测试指标", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
    for level in optical_core.MODEL_LEVELS:
        m = test_metrics.get(level, {})
        lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")
    lines += [
        "",
        "## 模块参数量",
        "",
        "| 模块 | Total | Trainable | Trainable Ratio |",
        "|------|------:|----------:|----------------:|",
    ]
    for name, info in param_breakdown.items():
        lines.append(
            f"| {name} | {int(info.get('total', 0)):,} | "
            f"{int(info.get('trainable', 0)):,} | {float(info.get('trainable_ratio', 0.0)):.2f}% |"
        )
    lines += [
        "",
        "## 训练参数",
        "",
        f"- epochs: {args.epochs}  batch_size: {args.batch_size}",
        f"- lr: {args.lr}  head_lr: {args.head_lr}  backbone_lr: {args.backbone_lr}",
        f"- weight_decay: {args.weight_decay}  label_smoothing: {args.label_smoothing}",
        f"- warmup_epochs: {args.warmup_epochs}  early_stopping_patience: {args.early_stopping_patience}",
        f"- lora_r: {args.lora_r}  lora_alpha: {args.lora_alpha}",
    ]
    for out_dir in (run_dir, ckpt_dir):
        with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def train(args) -> None:
    args.max_samples = getattr(args, "max_train_samples", None)
    if args.nir_fusion_mode == "spectral_residual":
        if abs(float(args.spectral_alpha_init) - 0.10) < 1e-8:
            args.spectral_alpha_init = 0.03
        if abs(float(args.spectral_alpha_max) - 0.60) < 1e-8:
            args.spectral_alpha_max = 0.15
        if abs(float(args.rgb_anchor_weight)) < 1e-12:
            args.rgb_anchor_weight = 0.05
        args.use_nir_indices = False if getattr(args, "disable_nir_indices", False) else True

    # architecture flags
    args.use_spectral_aux = not getattr(args, "no_spectral_aux", False) and not args.no_nir
    args.use_learned_resizer = False
    args.no_learned_resizer = True
    args.no_center_pool = True
    args.use_center_pool = False
    args.no_center_token_dropout = True
    args.use_clip = False
    args.no_sup = True
    args.no_cons = True
    args.w_clip = 0.0
    args.w_sup = 0.0
    args.w_cons = 0.0
    args.use_ndvi = True
    args.rgb_only = False
    if args.optical_backbone == "convnext_nir":
        args.checkpoint = args.convnext_checkpoint
    elif args.optical_backbone == "dinov3_nir":
        args.checkpoint = args.dinov3_checkpoint

    # path defaults required by v3 trainer
    if not hasattr(args, "ckpt_root") or args.ckpt_root is None:
        args.ckpt_root = DEFAULT_CKPT_ROOT
    if not hasattr(args, "exp_root") or args.exp_root is None:
        args.exp_root = DEFAULT_EXP_ROOT
    args.no_local_rgb = True    # removed from v7 architecture
    args.no_pad = False          # patch_pad is used
    args.no_token_fusion = True  # removed token-level fusion

    tag_parts = [args.optical_backbone]
    if args.no_nir:
        tag_parts.append("no_nir_rgb_only")
    elif getattr(args, 'no_spectral_aux', False):
        tag_parts.append("nir_nofusion")
    else:
        tag_parts.append("rgb_nir_fusion")
    if args.optical_backbone == "convnext_nir":
        tag_parts.append(args.convnext_variant)
        tag_parts.append(args.convnext_train_mode)
    elif args.optical_backbone == "dinov3_nir":
        tag_parts.append(args.dinov3_model_name.replace("_", ""))
        tag_parts.append(args.dinov3_train_mode)
        tag_parts.append(args.nir_fusion_mode)
        if args.use_nir_indices:
            tag_parts.append("niridx")
    else:
        tag_parts.append(f"lora_r{args.lora_r}")
    tag_parts.append(f"nir_alpha{args.spectral_alpha_init:.2f}".replace("0.", ""))
    tag_parts.append("no_sup")

    if args.optical_backbone == "convnext_nir":
        args.summary_title = "Optical ConvNeXt-NIR 纯图像训练结果"
        args.model_build_name = "ForestOpticalConvNeXtNIR"
        args.log_title = "ForestOpticalConvNeXtNIR (visual-only RGB CNN + NIR aux gate fusion)"

        class ConfiguredForestOpticalConvNeXtNIR(ForestOpticalConvNeXtNIR):
            """Inject ConvNeXt-specific CLI flags into the shared V7 trainer."""

            def __init__(self, **kwargs):
                kwargs["variant"] = args.convnext_variant
                kwargs["checkpoint_path"] = args.convnext_checkpoint
                kwargs["train_mode"] = args.convnext_train_mode
                super().__init__(**kwargs)

        model_cls = ConfiguredForestOpticalConvNeXtNIR
    elif args.optical_backbone == "dinov3_nir":
        args.summary_title = "Optical DINOv3-NIR 纯图像训练结果"
        args.model_build_name = "ForestOpticalDINOv3NIR"
        args.log_title = "ForestOpticalDINOv3NIR (visual-only RGB ViT + NIR aux gate fusion)"

        class ConfiguredForestOpticalDINOv3NIR(ForestOpticalDINOv3NIR):
            """Inject DINOv3-specific CLI flags into the shared V7 trainer."""

            def __init__(self, **kwargs):
                kwargs["model_name"] = args.dinov3_model_name
                kwargs["checkpoint_path"] = args.dinov3_checkpoint
                kwargs["train_mode"] = args.dinov3_train_mode
                kwargs["require_pretrained"] = True
                kwargs["nir_fusion_mode"] = args.nir_fusion_mode
                kwargs["use_nir_indices"] = args.use_nir_indices
                super().__init__(**kwargs)

        model_cls = ConfiguredForestOpticalDINOv3NIR
    else:
        args.summary_title = "Optical v7 (RGB ViT-L main + NIR CNN aux)"
        args.model_build_name = "ForestOpticalCLIPAdapterV7"
        args.log_title = "ForestOpticalCLIPAdapterV7 (RGB-main + NIR-aux gate fusion)"
        model_cls = ForestOpticalCLIPAdapterV7
    args.exp_tag_override = args.exp_tag or "_".join(tag_parts)

    optical_core.ModelClass = model_cls  # type: ignore[assignment]
    optical_core.DEFAULT_CKPT_ROOT = DEFAULT_CKPT_ROOT
    optical_core.DEFAULT_EXP_ROOT = DEFAULT_EXP_ROOT
    optical_core.main_with_args(args)

    matches = sorted(Path(args.exp_root).glob(f"*_{args.exp_tag_override}")) if os.path.isdir(args.exp_root) else []
    if matches:
        run_name = matches[-1].name
        _rewrite_summary(args, os.path.join(args.exp_root, run_name), os.path.join(args.ckpt_root, run_name))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="ForestOpticalCLIPAdapterV7 (RGB ViT-L main + NIR CNN aux) 训练")
    # Data settings.
    parser.add_argument("--train_csv", type=str,
                        default="data/forestllava_dataset/验证子数据集/validation_train_50species.csv")
    parser.add_argument("--val_csv", type=str,
                        default="data/forestllava_dataset/验证子数据集/validation_val_50species.csv")
    parser.add_argument("--test_csv", type=str,
                        default="data/forestllava_dataset/验证子数据集/validation_test_50species.csv")
    parser.add_argument("--image_dir", type=str,
                        default="data/forestllava_dataset/遥感影像/光学")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--ckpt_root", type=str, default=DEFAULT_CKPT_ROOT)
    parser.add_argument("--exp_root", type=str, default=DEFAULT_EXP_ROOT)
    parser.add_argument("--exp_tag", type=str, default="",
                        help="optional readable run tag; defaults to architecture-derived tag")

    # Model settings.
    parser.add_argument("--checkpoint", type=str,
                        default="artifacts/pretrained/RemoteCLIP/RemoteCLIP-ViT-L-14.pt")
    parser.add_argument("--optical_backbone", choices=["remoteclip_nir", "convnext_nir", "dinov3_nir"],
                        default="remoteclip_nir",
                        help="remoteclip_nir is the previous ViT mainline; dinov3_nir is visual-only ViT; convnext_nir is CNN ablation.")
    parser.add_argument("--convnext_checkpoint", type=str, default=DEFAULT_CONVNEXT_TINY_CKPT)
    parser.add_argument("--convnext_variant", choices=["convnext_tiny", "convnext_small"], default="convnext_tiny")
    parser.add_argument("--convnext_train_mode", choices=["frozen", "last_stage", "last2_stages", "full"],
                        default="last2_stages")
    parser.add_argument("--dinov3_checkpoint", type=str, default=DEFAULT_DINOV3_VITL16_DIR)
    parser.add_argument("--dinov3_model_name", choices=sorted(DINOV3_MODEL_NAMES),
                        default="vit_large_patch16_dinov3.sat493m")
    parser.add_argument("--dinov3_train_mode", choices=["frozen", "lora", "last_blocks", "full"],
                        default="lora")
    parser.add_argument("--ggt_checkpoint", type=str,
                        default="artifacts/pretrained/GGTClip/GGT_6M.pth")
    parser.add_argument("--clip_model", type=str,
                        default="artifacts/pretrained/CLIP/clip-vit-base-patch16")
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--target_tokens", type=int, default=64)

    # Training settings.
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--head_lr", type=float, default=3e-4)
    parser.add_argument("--backbone_lr", type=float, default=4e-5)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=4)
    parser.add_argument("--early_stopping_patience", type=int, default=12)
    parser.add_argument("--plateau_patience", type=int, default=4,
                        help="ReduceLROnPlateau patience")
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--mixed_precision", action="store_true", default=True)

    # LoRA
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--unfreeze_blocks", type=int, default=0)

    # Architecture options.
    parser.add_argument("--no_nir", action="store_true", help="RGB-only, no NIR at all")
    parser.add_argument("--no_spectral_aux", action="store_true",
                        help="disable NIR aux branch (RGB-only ViT-L)")
    parser.add_argument("--spectral_alpha_init", type=float, default=0.10,
                        help="initial α for RGB-NIR gate fusion")
    parser.add_argument("--spectral_alpha_max", type=float, default=0.60,
                        help="max α for RGB-NIR gate fusion")
    parser.add_argument("--nir_fusion_mode", choices=["legacy_gate", "spectral_residual"], default="legacy_gate",
                        help="legacy_gate is old V7; spectral_residual is DINOv3-NIRv2 weak residual fusion")
    parser.add_argument("--use_nir_indices", action="store_true",
                        help="for spectral_residual, use NIR, NIR-R, NDVI-like, and NIR/R cues")
    parser.add_argument("--disable_nir_indices", action="store_true",
                        help="keep spectral_residual on raw NIR only; useful for NoIndex ablation")
    parser.add_argument("--rgb_anchor_weight", type=float, default=0.0,
                        help="optional 1-cos(fused, RGB-anchor) regularizer for spectral residual NIR fusion")
    parser.add_argument("--nir_dropout_prob", type=float, default=0.1,
                        help="probability of dropping RGB R channel during training (NIR robustness)")
    parser.add_argument("--spectral_hidden_dim", type=int, default=64,
                        help="hidden dim in NIR encoder CNN")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
