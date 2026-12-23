"""Shared training loop for the current Optical encoder variants."""

from __future__ import annotations

import argparse, csv, json, logging, os, random, sys, warnings
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import rasterio
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Resize, RandomHorizontalFlip, RandomVerticalFlip
from torchvision.transforms.functional import rotate as F_rotate
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.getLogger("rasterio").setLevel(logging.ERROR)


from forest_clip.model.optical.optical_clip_adapter_v7 import ForestOpticalCLIPAdapterV7 as ModelClass
from forest_clip.losses.msi.hierarchical_losses import (
    CLIPContrastiveLoss, HierarchicalCrossEntropyLoss,
    LabelAwareHierarchicalConsistencyLoss, SupervisedContrastiveLoss,
)

CSV_LEVELS = ["level0", "level1_family", "level2_genus", "level3_species"]
MODEL_LEVELS = ["level0", "family", "genus", "species"]

DEFAULT_TRAIN_CSV = "data/forestllava_dataset/验证子数据集/validation_train_50species.csv"
DEFAULT_VAL_CSV = "data/forestllava_dataset/验证子数据集/validation_val_50species.csv"
DEFAULT_TEST_CSV = "data/forestllava_dataset/验证子数据集/validation_test_50species.csv"
DEFAULT_IMAGE_DIR = "data/forestllava_dataset/遥感影像/光学"
DEFAULT_CKPT = "artifacts/pretrained/RemoteCLIP/RemoteCLIP-ViT-L-14.pt"
DEFAULT_GGT = "artifacts/pretrained/GGTClip/GGT_6M.pth"
DEFAULT_CLIP_MODEL = "artifacts/pretrained/CLIP/clip-vit-base-patch16"
DEFAULT_CKPT_ROOT = "artifacts/checkpoints/forestclip_optical/adapter_v7_50species"
DEFAULT_EXP_ROOT = "outputs/experiments/forestclip/optical_adapter_v7_50species"


def build_image_index(image_dir: str) -> Dict[str, str]:
    index: Dict[str, str] = {}
    if not os.path.isdir(image_dir): return index
    for root, _, files in os.walk(image_dir):
        for name in files:
            if not name.lower().endswith(".tif"): continue
            sid = name.split("_", 1)[0].strip()
            if sid and sid not in index: index[sid] = os.path.join(root, name)
    return index


class OpticalTifDataset(Dataset):
    def __init__(self, csv_path, image_dir, input_size=224, max_samples=None,
                 training=False, image_index=None):
        self.image_index = image_index or build_image_index(image_dir)
        self.training = training
        self.resize = Resize((input_size, input_size), antialias=True)
        self.flip_h = RandomHorizontalFlip(p=0.3)
        self.flip_v = RandomVerticalFlip(p=0.3)
        self.samples: List[Dict] = []
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                sid = str(row["sample_id"]).strip()
                img_path = self.image_index.get(sid)
                if img_path is None: continue
                self.samples.append({"image_path": img_path, "csv_row": row})
                if max_samples and len(self.samples) >= max_samples: break

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        with rasterio.open(s["image_path"]) as src:
            img = src.read([1, 2, 3, 4]).astype(np.float32)
        img = img / 255.0
        img = torch.from_numpy(img)
        img = self.resize(img)
        if self.training:
            k = torch.randint(0, 4, ()).item()
            if k: img = F_rotate(img, k * 90)
            img = self.flip_h(img)
            img = self.flip_v(img)
            rgb = img[:3]
            b = torch.empty(1).uniform_(0.9, 1.1)
            c = torch.empty(1).uniform_(0.95, 1.05)
            mean_rgb = rgb.mean()
            rgb = ((rgb - mean_rgb) * c.item() + mean_rgb) * b.item()
            img[:3] = torch.clamp(rgb, 0.0, 1.0)
        return img, s["csv_row"]


def collate_fn(batch):
    return torch.stack([b[0] for b in batch], dim=0), [b[1] for b in batch]


def build_label_mappings(dataset):
    mappings = {m: OrderedDict() for m in MODEL_LEVELS}
    for s in dataset.samples:
        row = s["csv_row"]
        for mk, ck in zip(MODEL_LEVELS, CSV_LEVELS):
            name = str(row.get(ck, "")).strip()
            if name and name not in mappings[mk]: mappings[mk][name] = len(mappings[mk])
    return mappings


def labels_from_batch(csv_rows, mappings, device):
    labels = {m: torch.zeros(len(csv_rows), dtype=torch.long, device=device) for m in MODEL_LEVELS}
    for i, row in enumerate(csv_rows):
        for mk, ck in zip(MODEL_LEVELS, CSV_LEVELS):
            labels[mk][i] = mappings[mk].get(str(row.get(ck, "")).strip(), 0)
    return labels


def build_hierarchy_maps(dataset):
    sp_idx, ge_idx, fa_idx, l0_idx = {}, {}, {}, {}
    for s in dataset.samples:
        row = s["csv_row"]
        sp = str(row.get("level3_species","")).strip()
        ge = str(row.get("level2_genus","")).strip()
        fa = str(row.get("level1_family","")).strip()
        l0 = str(row.get("level0","")).strip()
        if sp and sp not in sp_idx: sp_idx[sp] = len(sp_idx)
        if ge and ge not in ge_idx: ge_idx[ge] = len(ge_idx)
        if fa and fa not in fa_idx: fa_idx[fa] = len(fa_idx)
        if l0 and l0 not in l0_idx: l0_idx[l0] = len(l0_idx)
    Ns, Ng, Nf = len(sp_idx), len(ge_idx), len(fa_idx)
    s2g = torch.full((Ns,), -1, dtype=torch.long)
    g2f = torch.full((Ng,), -1, dtype=torch.long)
    f2l = torch.full((Nf,), -1, dtype=torch.long)
    for s in dataset.samples:
        row = s["csv_row"]
        sp = str(row.get("level3_species","")).strip()
        ge = str(row.get("level2_genus","")).strip()
        fa = str(row.get("level1_family","")).strip()
        l0 = str(row.get("level0","")).strip()
        if sp in sp_idx and ge in ge_idx: s2g[sp_idx[sp]] = ge_idx[ge]
        if ge in ge_idx and fa in fa_idx: g2f[ge_idx[ge]] = fa_idx[fa]
        if fa in fa_idx and l0 in l0_idx: f2l[fa_idx[fa]] = l0_idx[l0]
    return {"species_to_genus": s2g, "genus_to_family": g2f, "family_to_level0": f2l}


def _text_data_from_rows(csv_rows):
    return [{f: str(r[f]).strip() for f in CSV_LEVELS} for r in csv_rows]


class OpticalTrainingLoss(nn.Module):
    def __init__(
        self,
        w_clip=0.0,
        w_sup=0.0,
        w_cons=0.0,
        label_smoothing=0.05,
        temperature=0.07,
        rgb_anchor_weight=0.0,
    ):
        super().__init__()
        self.clip_loss = CLIPContrastiveLoss(temperature=temperature)
        self.hce = HierarchicalCrossEntropyLoss(label_smoothing=label_smoothing)
        self.sup = SupervisedContrastiveLoss(temperature=0.1)
        self.cons = LabelAwareHierarchicalConsistencyLoss()
        self.w_clip = w_clip; self.w_sup = w_sup; self.w_cons = w_cons
        self.rgb_anchor_weight = float(rgb_anchor_weight)

    def forward(self, image_features, text_features, logits, labels, hierarchy_maps, clip_weight=1.0, extra_losses=None):
        image_features = torch.nan_to_num(image_features, nan=0.0, posinf=8.0, neginf=-8.0)
        text_features = torch.nan_to_num(text_features, nan=0.0, posinf=8.0, neginf=-8.0)
        logits = {k: torch.nan_to_num(v, nan=0.0, posinf=8.0, neginf=-8.0) for k, v in logits.items()}
        loss_hce = self.hce(logits, labels)
        loss_sup = self.sup(image_features, labels["species"])
        loss_cons = self.cons(logits, hierarchy_maps)
        loss_clip = self.clip_loss(image_features, text_features)
        loss_clip = torch.nan_to_num(loss_clip, nan=0.0)
        anchor_loss = image_features.new_tensor(0.0)
        if self.rgb_anchor_weight > 0 and extra_losses is not None:
            maybe_anchor = extra_losses.get("rgb_anchor_loss") if isinstance(extra_losses, dict) else None
            if isinstance(maybe_anchor, torch.Tensor):
                anchor_loss = torch.nan_to_num(maybe_anchor, nan=0.0, posinf=1.0, neginf=0.0)
        total = (self.w_clip * clip_weight * loss_clip + 1.0 * loss_hce
                 + self.w_sup * loss_sup + self.w_cons * loss_cons
                 + self.rgb_anchor_weight * anchor_loss)
        return total, {"clip": loss_clip.item(), "hce": loss_hce.item(),
                        "sup": loss_sup.item(), "cons": loss_cons.item(),
                        "rgb_anchor": float(anchor_loss.detach().cpu()),
                        "total": total.item()}


@torch.no_grad()
def evaluate(model, loader, mappings, device):
    model.eval()
    correct = {m: 0 for m in MODEL_LEVELS}
    total = 0
    for images, csv_rows in tqdm(loader, desc="Eval", leave=False):
        images = images.to(device)
        labels = labels_from_batch(csv_rows, mappings, device)
        out = model(images)
        for m in MODEL_LEVELS:
            correct[m] += (out["logits"][m].argmax(dim=1) == labels[m]).sum().item()
        total += images.size(0)
    return {m: 100.0 * correct[m] / total for m in MODEL_LEVELS}


@torch.no_grad()
def evaluate_topk(model, loader, mappings, device, k: int = 5):
    model.eval()
    correct_top1 = {m: 0 for m in MODEL_LEVELS}
    correct_top5 = {m: 0 for m in MODEL_LEVELS}
    total = 0
    for images, csv_rows in tqdm(loader, desc="Eval", leave=False):
        images = images.to(device)
        labels = labels_from_batch(csv_rows, mappings, device)
        out = model(images)
        for m in MODEL_LEVELS:
            logits = out["logits"][m]
            preds = logits.argmax(dim=1)
            correct_top1[m] += (preds == labels[m]).sum().item()
            _, topk_idx = logits.topk(min(k, logits.size(-1)), dim=1)
            correct_top5[m] += sum(labels[m][i].item() in topk_idx[i] for i in range(len(labels[m])))
        total += images.size(0)
    return {
        m: {
            "top1": 100.0 * correct_top1[m] / total if total else 0.0,
            "top5": 100.0 * correct_top5[m] / total if total else 0.0,
            "total": total,
        }
        for m in MODEL_LEVELS
    }


def train_epoch(model, loader, optimizer, loss_fn, mappings, hierarchy_maps,
                device, scaler, epoch, total_epochs, clip_weight=1.0):
    model.train()
    total_loss = 0.0; loss_comp = {"clip": 0.0, "hce": 0.0, "sup": 0.0, "cons": 0.0, "rgb_anchor": 0.0}
    n_batches = 0; skipped = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs}")
    for images, csv_rows in pbar:
        images = torch.nan_to_num(images.to(device), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        labels = labels_from_batch(csv_rows, mappings, device)
        text_data = _text_data_from_rows(csv_rows)
        optimizer.zero_grad()
        if scaler is not None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_contrastive(images, text_data)
                loss, ldict = loss_fn(out["global_feature"].float(), out["text_features"].float(),
                                      {k: v.float() for k, v in out["logits"].items()},
                                      labels, hierarchy_maps, clip_weight=clip_weight, extra_losses=out)
            if not torch.isfinite(loss):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                pbar.set_postfix({"skip_nan": skipped})
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
        else:
            out = model.forward_contrastive(images, text_data)
            loss, ldict = loss_fn(out["global_feature"], out["text_features"],
                                  out["logits"], labels, hierarchy_maps, clip_weight=clip_weight, extra_losses=out)
            if not torch.isfinite(loss):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                pbar.set_postfix({"skip_nan": skipped})
                continue
            loss.backward(); optimizer.step()
        total_loss += loss.item()
        for k in loss_comp: loss_comp[k] += ldict.get(k, 0.0)
        n_batches += 1
        pbar.set_postfix({k: f"{v:.4f}" for k, v in ldict.items()})
    if n_batches == 0:
        return {**loss_comp, "total": float("inf")}
    return {k: v / n_batches for k, v in {**loss_comp, "total": total_loss}.items()}


def save_checkpoint(model, optimizer, scheduler, epoch, val_acc, path, label_mappings=None, args=None):
    payload = dict(epoch=epoch, model_state_dict=model.state_dict(),
                     optimizer_state_dict=optimizer.state_dict(),
                     scheduler_state_dict=scheduler.state_dict() if scheduler else None,
                     val_acc=val_acc)
    if label_mappings:
        payload["label_mappings"] = {level: dict(mapping) for level, mapping in label_mappings.items()}
        payload["class_order"] = {
            level: [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]
            for level, mapping in label_mappings.items()
        }
        payload["num_classes"] = {level: len(mapping) for level, mapping in label_mappings.items()}
    if args is not None:
        payload["data_contract"] = {
            "train_csv": args.train_csv,
            "val_csv": args.val_csv,
            "test_csv": args.test_csv,
        }
    torch.save(payload, path)


def build_parser():
    parser = argparse.ArgumentParser(description="ForestOpticalCLIPAdapterV7 训练")
    parser.add_argument("--train_csv", default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val_csv", default=DEFAULT_VAL_CSV)
    parser.add_argument("--test_csv", default=DEFAULT_TEST_CSV)
    parser.add_argument("--image_dir", default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--ggt_checkpoint", default=DEFAULT_GGT)
    parser.add_argument("--clip_model", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--early_stopping_patience", type=int, default=8)
    parser.add_argument("--plateau_patience", type=int, default=4,
                        help="ReduceLROnPlateau patience (epochs without improvement before lr decay)")
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--mixed_precision", action="store_true", default=True)
    parser.add_argument("--w_clip", type=float, default=0.0)
    parser.add_argument("--w_sup", type=float, default=0.2)
    parser.add_argument("--w_cons", type=float, default=0.0)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--target_tokens", type=int, default=64)
    parser.add_argument("--ckpt_root", default=DEFAULT_CKPT_ROOT)
    parser.add_argument("--exp_root", default=DEFAULT_EXP_ROOT)
    parser.add_argument("--exp_tag", default="", help="Formal run tag appended to the timestamp.")
    # Ablation
    parser.add_argument("--use_clip", action="store_true")
    parser.add_argument("--no_nir", action="store_true")
    parser.add_argument("--rgb_only", action="store_true")
    parser.add_argument("--no_local_rgb", action="store_true")
    parser.add_argument("--no_pad", action="store_true")
    parser.add_argument("--no_cons", action="store_true")
    parser.add_argument("--no_sup", action="store_true")
    return parser


def main_with_args(args):

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    exp_tag = getattr(args, "exp_tag_override", None) or getattr(args, "exp_tag", "")
    run_name = f"{timestamp}_{exp_tag}" if exp_tag else timestamp
    ckpt_dir = os.path.join(args.ckpt_root, run_name)
    exp_dir = os.path.join(args.exp_root, run_name)
    os.makedirs(ckpt_dir, exist_ok=True); os.makedirs(exp_dir, exist_ok=True)

    use_nir = not args.no_nir and not args.rgb_only
    use_clip = args.use_clip

    print("=" * 60)
    summary_title = getattr(args, "summary_title", "Optical v3 训练结果")
    model_build_name = getattr(args, "model_build_name", "ForestOpticalCLIPAdapterV7")
    log_title = getattr(args, "log_title", "ForestOpticalCLIPAdapterV7 训练")

    print(f"{log_title}")
    print(f"  NIR: {use_nir}  CLIP: {use_clip}  LocalRGB: {not args.no_local_rgb}")
    print(f"  LoRA: r={args.lora_r} α={args.lora_alpha}")
    print(f"  input_size: {args.input_size}  target_tokens: {args.target_tokens}  epochs: {args.epochs}  batch: {args.batch_size}  lr: {args.lr}")
    print(f"  ckpt: {ckpt_dir}")
    print("=" * 60)

    print("\n[Data] Loading...")
    image_index = build_image_index(args.image_dir)
    train_ds = OpticalTifDataset(args.train_csv, args.image_dir, input_size=args.input_size, max_samples=args.max_samples,
                                  training=True, image_index=image_index)
    val_ds = OpticalTifDataset(args.val_csv, args.image_dir, input_size=args.input_size,
                               max_samples=args.max_val_samples, training=False, image_index=image_index)
    test_ds = OpticalTifDataset(args.test_csv, args.image_dir, input_size=args.input_size,
                                max_samples=args.max_test_samples, training=False, image_index=image_index)

    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True,
                               num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False,
                             num_workers=args.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False,
                              num_workers=args.num_workers, collate_fn=collate_fn)

    mappings = build_label_mappings(train_ds)
    hierarchy_maps = build_hierarchy_maps(train_ds)
    num_classes = {m: len(mappings[m]) for m in MODEL_LEVELS}
    print(f"  train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")
    for m in MODEL_LEVELS: print(f"  {m}: {num_classes[m]} 类")

    print(f"\n[Model] Building {model_build_name}...")
    model_kwargs = dict(
        checkpoint_path=args.checkpoint,
        ggt_checkpoint_path=args.ggt_checkpoint if use_clip else "",
        clip_model_name=args.clip_model,
        input_size=args.input_size,
        num_level0=num_classes["level0"], num_family=num_classes["family"],
        num_genus=num_classes["genus"], num_species=num_classes["species"],
        use_nir=use_nir, rgb_only=args.rgb_only,
        use_local_rgb_branch=not args.no_local_rgb,
        use_patch_pad=not args.no_pad,
        use_text_contrastive=use_clip, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        target_tokens=args.target_tokens,
    )
    # v6: Partial-FT mode
    unfreeze_blk = getattr(args, "unfreeze_blocks", 0)
    if unfreeze_blk > 0:
        model_kwargs["unfreeze_blocks"] = unfreeze_blk
    # v6: FiLM and learned resizer flags
    for _key in (
        "use_film", "use_learned_resizer", "film_mode", "film_layers",
        "use_center_pool", "center_pool_strength",
        "use_center_token_dropout", "center_token_dropout",
        "use_ndvi", "use_token_fusion", "use_local_rgb_branch",
        "use_spectral_aux", "spectral_alpha_init", "spectral_alpha_max",
        "spectral_hidden_dim", "no_spectral_aux", "nir_dropout_prob",
        "nir_fusion_mode", "use_nir_indices",
    ):
        if hasattr(args, _key):
            model_kwargs[_key] = getattr(args, _key)
    model = ModelClass(**model_kwargs).to(device)
    print(f"  Parameters: {model.trainable_param_info()}")

    loss_fn = OpticalTrainingLoss(
        w_clip=args.w_clip if use_clip else 0.0,
        w_sup=0.0 if args.no_sup else args.w_sup,
        w_cons=0.0 if args.no_cons else args.w_cons,
        label_smoothing=args.label_smoothing,
        rgb_anchor_weight=getattr(args, "rgb_anchor_weight", 0.0),
    )
    use_amp = bool(args.mixed_precision and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    if hasattr(model, 'parameter_groups'):
        head_lr = getattr(args, 'head_lr', args.lr)
        backbone_lr = getattr(args, 'backbone_lr', args.lr * 0.2)
        optimizer = AdamW(model.parameter_groups(args.lr, head_lr, backbone_lr),
                          lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                           lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=args.plateau_patience, min_lr=1e-6)

    best_val_sp = -1.0; best_epoch = 0; patience_counter = 0

    print(f"\n{'='*60}\n  Training\n{'='*60}")
    for epoch in range(1, args.epochs + 1):
        if epoch <= args.warmup_epochs:
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * epoch / args.warmup_epochs

        clip_weight = 0.0
        if use_clip and epoch > args.warmup_epochs:
            clip_weight = min(1.0, (epoch - args.warmup_epochs) / 5)

        train_losses = train_epoch(model, train_loader, optimizer, loss_fn, mappings,
                                    hierarchy_maps, device, scaler, epoch, args.epochs, clip_weight)
        val_acc = evaluate(model, val_loader, mappings, device)

        nir_a = model.nir_alpha.item() if getattr(model, "nir_alpha", None) is not None else 0.0
        local_a = model.local_rgb_alpha.item() if getattr(model, "local_rgb_alpha", None) is not None else 0.0
        print(f"Epoch {epoch}: loss={train_losses['total']:.4f}  "
              f"val_l0={val_acc['level0']:.1f}%  val_fam={val_acc['family']:.1f}%  "
              f"val_gen={val_acc['genus']:.1f}%  val_sp={val_acc['species']:.1f}%  "
              f"α_rgb={local_a:.4f}  α_nir={nir_a:.4f}")

        if val_acc["species"] > best_val_sp:
            best_val_sp = val_acc["species"]; best_epoch = epoch; patience_counter = 0
            save_checkpoint(model, optimizer, scheduler, epoch, val_acc,
                            os.path.join(ckpt_dir, "best_model.pth"), mappings, args)
            print(f"  ✓ 新最优 (species={best_val_sp:.2f}%)")
        else:
            patience_counter += 1

        scheduler.step(val_acc["species"])
        if patience_counter >= args.early_stopping_patience:
            print(f"  Early stopping at epoch {epoch}"); break

    print(f"\n训练完成! 最佳 val species: {best_val_sp:.2f}% @ epoch {best_epoch}")

    # Test
    print(f"\n{'='*60}\n  测试集评估\n{'='*60}")
    best_pth = os.path.join(ckpt_dir, "best_model.pth")
    if os.path.exists(best_pth):
        best_ckpt = torch.load(best_pth, map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    best_val_metrics = evaluate_topk(model, val_loader, mappings, device)
    test_metrics = evaluate_topk(model, test_loader, mappings, device)
    for m in MODEL_LEVELS:
        print(f"  {m:10s} Top-1: {test_metrics[m]['top1']:6.2f}%")
    print("=" * 60)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ablation_flags = {
        "rgb_only": bool(args.rgb_only),
        "no_nir": bool(args.no_nir),
        "no_local_rgb": bool(args.no_local_rgb),
        "use_clip": bool(use_clip),
        "no_sup": bool(args.no_sup),
        "no_cons": bool(args.no_cons),
    }
    metrics = dict(timestamp=timestamp, seed=args.seed, device=str(device),
                   config=vars(args),
                   data=dict(train=len(train_ds), val=len(val_ds), test=len(test_ds),
                             num_classes=num_classes),
                   model_stats=dict(
                       total_params=total_params,
                       trainable_params=trainable_params,
                       trainable_ratio=round(trainable_params / total_params * 100.0, 4) if total_params > 0 else 0.0,
                   ),
                   ablation_flags=ablation_flags,
                   best_epoch=best_epoch, best_val_species=best_val_sp,
                   local_rgb_alpha_final=model.local_rgb_alpha.item() if getattr(model, "local_rgb_alpha", None) is not None else 0.0,
                   nir_alpha_final=model.nir_alpha.item() if getattr(model, "nir_alpha", None) is not None else 0.0,
                   val_metrics={m: {"top1": round(best_val_metrics[m]["top1"], 2), "top5": round(best_val_metrics[m]["top5"], 2), "total": best_val_metrics[m]["total"]} for m in MODEL_LEVELS},
                   test_metrics={m: {"top1": round(test_metrics[m]["top1"], 2), "top5": round(test_metrics[m]["top5"], 2), "total": test_metrics[m]["total"]} for m in MODEL_LEVELS})
    with open(os.path.join(exp_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    lines = [f"# {summary_title}", "",
             f"- 时间: `{timestamp}`  seed: `{args.seed}`",
             f"- run_name: `{run_name}`",
             f"- NIR: {use_nir}  CLIP: {use_clip}  LocalRGB: {not args.no_local_rgb}",
             f"- 参数量: total `{total_params:,}` / trainable `{trainable_params:,}` / trainable_ratio `{trainable_params / total_params * 100.0:.2f}%`",
             f"- LoRA: r={args.lora_r} α={args.lora_alpha}",
             f"- target_tokens: {args.target_tokens}",
             f"- train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}",
             f"- best_val_species: {best_val_sp:.2f}% @ epoch {best_epoch}",
             "", "## 最优 Epoch 验证指标", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
    for m in MODEL_LEVELS:
        mm = best_val_metrics[m]
        lines.append(f"| {m} | {mm['top1']:.2f}% | {mm['top5']:.2f}% | {mm['total']} |")
    lines += ["", "## 测试指标", "", "| 层级 | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
    for m in MODEL_LEVELS:
        mm = test_metrics[m]
        lines.append(f"| {m} | {mm['top1']:.2f}% | {mm['top5']:.2f}% | {mm['total']} |")
    lines += [
        "",
        "## 消融与训练参数",
        "",
        f"- rgb_only: {ablation_flags['rgb_only']}",
        f"- no_nir: {ablation_flags['no_nir']}",
        f"- no_local_rgb: {ablation_flags['no_local_rgb']}",
        f"- use_clip: {ablation_flags['use_clip']}",
        f"- no_sup: {ablation_flags['no_sup']}",
        f"- no_cons: {ablation_flags['no_cons']}",
        f"- input_size: {args.input_size}",
        f"- epochs: {args.epochs}",
        f"- batch_size: {args.batch_size}",
        f"- lr: {args.lr}",
        f"- weight_decay: {args.weight_decay}",
        f"- warmup_epochs: {args.warmup_epochs}",
        f"- label_smoothing: {args.label_smoothing}",
        f"- w_clip: {args.w_clip if use_clip else 0.0}",
        f"- w_sup: {0.0 if args.no_sup else args.w_sup}",
        f"- w_cons: {0.0 if args.no_cons else args.w_cons}",
    ]
    for d in [exp_dir, ckpt_dir]:
        with open(os.path.join(d, "summary.md"), "w") as f:
            f.write("\n".join(lines) + "\n")
    print(f"\nDone! ckpt: {ckpt_dir}  log: {exp_dir}")


def main():
    parser = build_parser()
    args = parser.parse_args()
    main_with_args(args)


if __name__ == "__main__":
    main()
