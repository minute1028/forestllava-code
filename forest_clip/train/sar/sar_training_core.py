"""Shared training loop for the current SAR encoder."""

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
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.getLogger("rasterio").setLevel(logging.ERROR)


from forest_clip.model.sar.sar_encoder_v7 import ForestCLIPSAREncoderV7 as ModelClass
from forest_clip.losses.msi.hierarchical_losses import (
    CLIPContrastiveLoss, HierarchicalCrossEntropyLoss,
    LabelAwareHierarchicalConsistencyLoss, SupervisedContrastiveLoss,
)

CSV_LEVELS = ["level0", "level1_family", "level2_genus", "level3_species"]
MODEL_LEVELS = ["level0", "family", "genus", "species"]

DEFAULT_TRAIN_CSV = "data/forestllava_dataset/验证子数据集/validation_train_50species.csv"
DEFAULT_VAL_CSV = "data/forestllava_dataset/验证子数据集/validation_val_50species.csv"
DEFAULT_TEST_CSV = "data/forestllava_dataset/验证子数据集/validation_test_50species.csv"
DEFAULT_IMAGE_DIR = "data/forestllava_dataset/遥感影像/SAR"
DEFAULT_CKPT_ROOT = "artifacts/checkpoints/forestclip_sar/sar_v7_50species"
DEFAULT_EXP_ROOT = "outputs/experiments/forestclip/sar_v7_50species"


def build_image_index(d):
    idx = {}
    if not os.path.isdir(d): return idx
    for r, _, fs in os.walk(d):
        for n in fs:
            if not n.lower().endswith(".tif"): continue
            sid = n.split("_", 1)[0].strip()
            if sid and sid not in idx: idx[sid] = os.path.join(r, n)
    return idx


class SARDataset(Dataset):
    def __init__(self, c, d, mx=None, ix=None):
        self.ix = ix or build_image_index(d)
        self.s = []
        with open(c, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                sid = str(r["sample_id"]).strip(); p = self.ix.get(sid)
                if p is None: continue
                self.s.append({"p": p, "r": r})
                if mx and len(self.s) >= mx: break
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        s = self.s[i]
        with rasterio.open(s["p"]) as src: img = src.read([1, 2]).astype(np.float32)
        return torch.from_numpy(img).unsqueeze(0), s["r"]


def coll(b): return torch.stack([x[0] for x in b], dim=0), [x[1] for x in b]


def build_label_mappings(ds):
    mp = {m: OrderedDict() for m in MODEL_LEVELS}
    for s in ds.s:
        r = s["r"]
        for mk, ck in zip(MODEL_LEVELS, CSV_LEVELS):
            n = str(r.get(ck, "")).strip()
            if n and n not in mp[mk]: mp[mk][n] = len(mp[mk])
    return mp


def labels_from_batch(rows, mp, dev):
    lb = {m: torch.zeros(len(rows), dtype=torch.long, device=dev) for m in MODEL_LEVELS}
    for i, r in enumerate(rows):
        for mk, ck in zip(MODEL_LEVELS, CSV_LEVELS):
            lb[mk][i] = mp[mk].get(str(r.get(ck, "")).strip(), 0)
    return lb


def build_hierarchy_maps(ds):
    sp_i, ge_i, fa_i, l0_i = {}, {}, {}, {}
    for s in ds.s:
        r = s["r"]
        for n, im in [("level3_species", sp_i), ("level2_genus", ge_i),
                       ("level1_family", fa_i), ("level0", l0_i)]:
            v = str(r.get(n, "")).strip()
            if v and v not in im: im[v] = len(im)
    Ns, Ng, Nf = len(sp_i), len(ge_i), len(fa_i)
    s2g = torch.full((Ns,), -1, dtype=torch.long)
    g2f = torch.full((Ng,), -1, dtype=torch.long)
    f2l = torch.full((Nf,), -1, dtype=torch.long)
    for s in ds.s:
        r = s["r"]
        sp = str(r.get("level3_species", "")).strip()
        ge = str(r.get("level2_genus", "")).strip()
        fa = str(r.get("level1_family", "")).strip()
        l0 = str(r.get("level0", "")).strip()
        if sp in sp_i and ge in ge_i: s2g[sp_i[sp]] = ge_i[ge]
        if ge in ge_i and fa in fa_i: g2f[ge_i[ge]] = fa_i[fa]
        if fa in fa_i and l0 in l0_i: f2l[fa_i[fa]] = l0_i[l0]
    return {"species_to_genus": s2g, "genus_to_family": g2f, "family_to_level0": f2l}


def _td(rows): return [{f: str(r[f]).strip() for f in CSV_LEVELS} for r in rows]


class SARTrainingLoss(nn.Module):
    def __init__(self, wc=0.0, ws=0.0, wo=0.0, ls=0.05, temp=0.07):
        super().__init__()
        self.cl = CLIPContrastiveLoss(temperature=temp)
        self.hc = HierarchicalCrossEntropyLoss(label_smoothing=ls)
        self.sp = SupervisedContrastiveLoss(temperature=0.1)
        self.co = LabelAwareHierarchicalConsistencyLoss()
        self.wc, self.ws, self.wo = wc, ws, wo

    def forward(self, im, tx, lg, lb, hm, cw=1.0):
        lc = self.cl(im, tx); lh = self.hc(lg, lb)
        ls = self.sp(im, lb["species"]); lo = self.co(lg, hm)
        t = self.wc * cw * lc + 1.0 * lh + self.ws * ls + self.wo * lo
        return t, {"clip": lc.item(), "hce": lh.item(), "sup": ls.item(), "cons": lo.item(), "total": t.item()}


@torch.no_grad()
def evaluate(m, ld, mp, dev):
    m.eval(); c = {k: 0 for k in MODEL_LEVELS}; t = 0
    for im, rs in tqdm(ld, desc="Eval", leave=False):
        im = im.to(dev); lb = labels_from_batch(rs, mp, dev)
        o = m(im)
        for k in MODEL_LEVELS: c[k] += (o["logits"][k].argmax(dim=1) == lb[k]).sum().item()
        t += im.size(0)
    return {k: 100.0 * c[k] / t for k in MODEL_LEVELS}


@torch.no_grad()
def evaluate_topk(m, ld, mp, dev, k: int = 5):
    m.eval()
    top1 = {kk: 0 for kk in MODEL_LEVELS}
    top5 = {kk: 0 for kk in MODEL_LEVELS}
    total = 0
    for im, rs in tqdm(ld, desc="Eval", leave=False):
        im = im.to(dev); lb = labels_from_batch(rs, mp, dev)
        o = m(im)
        for kk in MODEL_LEVELS:
            logits = o["logits"][kk]
            pred = logits.argmax(dim=1)
            top1[kk] += (pred == lb[kk]).sum().item()
            _, topk_idx = logits.topk(min(k, logits.size(-1)), dim=1)
            top5[kk] += sum(lb[kk][i].item() in topk_idx[i] for i in range(len(lb[kk])))
        total += im.size(0)
    return {
        kk: {
            "top1": 100.0 * top1[kk] / total if total else 0.0,
            "top5": 100.0 * top5[kk] / total if total else 0.0,
            "total": total,
        }
        for kk in MODEL_LEVELS
    }


def train_epoch(m, ld, opt, lf, mp, hm, dev, sc, ep, te, cw=1.0, grad_clip=1.0):
    m.train(); tl = 0.0; cp = {"clip": 0, "hce": 0, "sup": 0, "cons": 0}; nb = 0
    pb = tqdm(ld, desc=f"Epoch {ep}/{te}")
    for im, rs in pb:
        im = im.to(dev); lb = labels_from_batch(rs, mp, dev); td = _td(rs)
        opt.zero_grad()
        if sc is not None:
            with torch.cuda.amp.autocast():
                o = m.forward_contrastive(im, td)
                loss, ld2 = lf(o["global_feature"].float(), o["text_features"].float(),
                               {k: v.float() for k, v in o["logits"].items()}, lb, hm, cw)
            sc.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], grad_clip)
            sc.step(opt); sc.update()
        else:
            o = m.forward_contrastive(im, td)
            loss, ld2 = lf(o["global_feature"], o["text_features"], o["logits"], lb, hm, cw)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], grad_clip)
            opt.step()
        tl += loss.item()
        for k in cp: cp[k] += ld2.get(k, 0)
        nb += 1; pb.set_postfix({k: f"{v:.4f}" for k, v in ld2.items()})
    return {k: v / nb for k, v in {**cp, "total": tl}.items()}


def sv(m, opt, sch, ep, va, p, label_mappings=None, args=None):
    payload = dict(epoch=ep, model_state_dict=m.state_dict(),
                     optimizer_state_dict=opt.state_dict(),
                     scheduler_state_dict=sch.state_dict() if sch else None,
                     val_acc=va)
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
    torch.save(payload, p)


def build_parser():
    p = argparse.ArgumentParser(description="SAR v4 train")
    p.add_argument("--train_csv", default=DEFAULT_TRAIN_CSV)
    p.add_argument("--val_csv", default=DEFAULT_VAL_CSV)
    p.add_argument("--test_csv", default=DEFAULT_TEST_CSV)
    p.add_argument("--image_dir", default=DEFAULT_IMAGE_DIR)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch_size", type=int, default=96)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--head_lr", type=float, default=2.5e-4)
    p.add_argument("--backbone_lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_epochs", type=int, default=4)
    p.add_argument("--early_stopping_patience", type=int, default=9)
    p.add_argument("--plateau_patience", type=int, default=4,
                   help="ReduceLROnPlateau patience (epochs without improvement before lr decay)")
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--resize_to", type=int, default=224)
    p.add_argument("--w_clip", type=float, default=0.0)
    p.add_argument("--w_sup", type=float, default=0.0)
    p.add_argument("--w_cons", type=float, default=0.0)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--stage1_epochs", type=int, default=5)
    p.add_argument("--stage2_epochs", type=int, default=12)
    p.add_argument("--mixed_precision", action="store_true", default=True)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT_ROOT)
    p.add_argument("--exp_root", default=DEFAULT_EXP_ROOT)
    # Ablation
    p.add_argument("--use_clip", action="store_true")
    p.add_argument("--no_pfr", action="store_true")
    p.add_argument("--no_srgp", action="store_true")
    p.add_argument("--no_msta", action="store_true")
    p.add_argument("--no_raw_stats", action="store_true", default=True)
    p.add_argument("--use_raw_stats", dest="no_raw_stats", action="store_false",
                   help="显式开启 RAW stats/branch (当前 final 默认关闭)")
    p.add_argument("--no_cons", action="store_true")
    p.add_argument("--no_sup", action="store_true")
    return p


def main_with_args(args):

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    exp_tag = getattr(args, "exp_tag_override", None)
    run_name = f"{ts}_{exp_tag}" if exp_tag else ts
    ck = os.path.join(args.ckpt_root, run_name); ex = os.path.join(args.exp_root, run_name)
    os.makedirs(ck, exist_ok=True); os.makedirs(ex, exist_ok=True)

    print("=" * 60)
    log_title = getattr(args, "log_title", "SAR v4 Training")
    summary_title = getattr(args, "summary_title", "SAR v4 Results")
    print(f"{log_title}  PFR:{not args.no_pfr} SRGP:{not args.no_srgp} MSTA:{not args.no_msta} RAW:{not args.no_raw_stats} NATIVE:True")
    print(f"  epochs:{args.epochs}  batch:{args.batch_size}  lr:{args.lr}  head_lr:{args.head_lr}  backbone_lr:{args.backbone_lr}  wd:{args.weight_decay}")
    print(f"  resize:{args.resize_to}  staged_ft: stage1={args.stage1_epochs} stage2={args.stage2_epochs}  loss: hce + {0.0 if args.no_sup else args.w_sup:g}*sup + {0.0 if args.no_cons else args.w_cons:g}*cons")
    print("=" * 60)

    print("\n[Data]")
    ix = build_image_index(args.image_dir)
    tr = SARDataset(args.train_csv, args.image_dir, args.max_samples, ix)
    va = SARDataset(args.val_csv, args.image_dir, args.max_val_samples, ix)
    te = SARDataset(args.test_csv, args.image_dir, args.max_test_samples, ix)
    tl = DataLoader(tr, args.batch_size, True, num_workers=args.num_workers, collate_fn=coll)
    vl = DataLoader(va, args.batch_size, False, num_workers=args.num_workers, collate_fn=coll)
    xl = DataLoader(te, args.batch_size, False, num_workers=args.num_workers, collate_fn=coll)
    mp = build_label_mappings(tr); hm = build_hierarchy_maps(tr)
    nc = {m: len(mp[m]) for m in MODEL_LEVELS}
    print(f"  train:{len(tr)} val:{len(va)} test:{len(te)}")

    print("\n[Model]")
    model = ModelClass(
        dropout=args.dropout,
        num_level0=nc["level0"], num_family=nc["family"],
        num_genus=nc["genus"], num_species=nc["species"],
        use_text_contrastive=args.use_clip,
        use_pfr=not args.no_pfr,
        use_srgp=not args.no_srgp,
        use_msta=not args.no_msta,
        use_raw_stats=not args.no_raw_stats,
        use_learned_resize=getattr(args, 'learned_resize', None),
        use_speckle_norm=not getattr(args, "no_speckle_norm", False),
        use_sar_prior=not getattr(args, "no_sar_prior", False),
        center_weighted_prior=not getattr(args, "uniform_prior_stats", False),
        use_center_spatial_dropout=not getattr(args, "no_center_spatial_dropout", False),
        center_spatial_dropout=getattr(args, "center_spatial_dropout", 0.05),
        init_from_effb0_baseline=getattr(args, "init_from_effb0_baseline", None),
        resize_to=args.resize_to,
        use_simple_cnn=getattr(args, "use_simple_cnn", False),
        use_decur_sar=getattr(args, "use_decur_sar", False),
    ).to(dev)
    model.set_train_stage(1)
    print(f"  Params: {model.trainable_param_info()}")

    lf = SARTrainingLoss(wc=args.w_clip if args.use_clip else 0.0,
                   ws=0.0 if args.no_sup else args.w_sup,
                   wo=0.0 if args.no_cons else args.w_cons,
                   ls=args.label_smoothing)
    use_amp = bool(args.mixed_precision and dev.type == "cuda")
    sc = torch.cuda.amp.GradScaler() if use_amp else None
    opt = AdamW(model.parameter_groups(args.lr, args.head_lr, args.backbone_lr), lr=args.lr, weight_decay=args.weight_decay)
    sch = ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=args.plateau_patience, min_lr=1e-6)

    bs, be, pt = -1.0, 0, 0
    cur_stage = 1
    for ep in range(1, args.epochs + 1):
        next_stage = 1 if ep <= args.stage1_epochs else (2 if ep <= args.stage2_epochs else 3)
        if next_stage != cur_stage:
            cur_stage = next_stage
            model.set_train_stage(cur_stage)
            opt = AdamW(model.parameter_groups(args.lr, args.head_lr, args.backbone_lr), lr=args.lr, weight_decay=args.weight_decay)
            sch = ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=args.plateau_patience, min_lr=1e-6)
            print(f"  Switch to finetune stage {cur_stage}: {model.trainable_param_info()}")
        if ep <= args.warmup_epochs:
            for pg in opt.param_groups:
                target_lr = pg.get("initial_lr", pg["lr"])
                pg["lr"] = target_lr * ep / args.warmup_epochs
        cw = 0.0
        if args.use_clip and ep > args.warmup_epochs: cw = min(1.0, (ep - args.warmup_epochs) / 5)
        tl2 = train_epoch(model, tl, opt, lf, mp, hm, dev, sc, ep, args.epochs, cw, args.grad_clip)
        va2 = evaluate(model, vl, mp, dev)
        native_a = model.native_alpha.item() if getattr(model, "native_alpha", None) is not None else 0.0
        print(f"Epoch {ep}: loss={tl2['total']:.4f}  "
              f"val_l0={va2['level0']:.1f}%  val_fam={va2['family']:.1f}%  "
              f"val_gen={va2['genus']:.1f}%  val_sp={va2['species']:.1f}%  "
              f"α_native={native_a:.4f}")
        if va2["species"] > bs:
            bs, be, pt = va2["species"], ep, 0
            sv(model, opt, sch, ep, va2, os.path.join(ck, "best_model.pth"), mp, args)
            print(f"  New best (species={bs:.2f}%)")
        else: pt += 1
        sch.step(va2["species"])
        if pt >= args.early_stopping_patience: print(f"  Early stop @ {ep}"); break
    print(f"\nDone! Best val: {bs:.2f}% @ epoch {be}")

    print(f"\n{'='*60}\n  Test\n{'='*60}")
    bp = os.path.join(ck, "best_model.pth")
    if os.path.exists(bp):
        bc = torch.load(bp, map_location=dev); model.load_state_dict(bc["model_state_dict"], strict=True)
    best_val_metrics = evaluate_topk(model, vl, mp, dev)
    test_metrics = evaluate_topk(model, xl, mp, dev)
    for m in MODEL_LEVELS:
        print(f"  {m:10s} Top-1: {test_metrics[m]['top1']:6.2f}%")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ablation_flags = {
        "no_pfr": bool(args.no_pfr),
        "no_srgp": bool(args.no_srgp),
        "no_msta": bool(args.no_msta),
        "no_raw_stats": bool(args.no_raw_stats),
        "use_clip": bool(args.use_clip),
        "no_sup": bool(args.no_sup),
        "no_cons": bool(args.no_cons),
        "learned_resize": bool(getattr(args, "learned_resize", True)),
    }
    mt = dict(timestamp=ts, run_name=run_name, seed=args.seed, config=vars(args),
              data=dict(train=len(tr), val=len(va), test=len(te), num_classes=nc),
              model_stats=dict(
                  total_params=total_params,
                  trainable_params=trainable_params,
                  trainable_ratio=round(trainable_params / total_params * 100.0, 4) if total_params > 0 else 0.0,
              ),
              ablation_flags=ablation_flags,
              best_epoch=be, best_val_species=bs,
              native_alpha_final=model.native_alpha.item() if getattr(model, "native_alpha", None) is not None else 0.0,
              val_metrics={m: {"top1": round(best_val_metrics[m]["top1"], 2), "top5": round(best_val_metrics[m]["top5"], 2), "total": best_val_metrics[m]["total"]} for m in MODEL_LEVELS},
              test_metrics={m: {"top1": round(test_metrics[m]["top1"], 2), "top5": round(test_metrics[m]["top5"], 2), "total": test_metrics[m]["total"]} for m in MODEL_LEVELS})
    with open(os.path.join(ex, "metrics.json"), "w") as f: json.dump(mt, f, indent=2, default=str)

    ls = [f"# {summary_title}", "", f"- Time: `{ts}`  run_name: `{run_name}`  PFR:{not args.no_pfr} SRGP:{not args.no_srgp} MSTA:{not args.no_msta} RAW:{not args.no_raw_stats} NATIVE:True",
          f"- Params: total `{total_params:,}` / trainable `{trainable_params:,}` / trainable_ratio `{trainable_params / total_params * 100.0:.2f}%`",
          f"- train:{len(tr)} val:{len(va)} test:{len(te)}", f"- best_val: {bs:.2f}% @ {be}",
          f"- resize_to: {args.resize_to}",
          f"- loss: w_clip={args.w_clip if args.use_clip else 0.0} w_sup={0.0 if args.no_sup else args.w_sup} w_cons={0.0 if args.no_cons else args.w_cons}",
          "", "## Best Val", "", "| Level | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
    for m in MODEL_LEVELS:
        mm = best_val_metrics[m]
        ls.append(f"| {m} | {mm['top1']:.2f}% | {mm['top5']:.2f}% | {mm['total']} |")
    ls += ["", "## Test", "", "| Level | Top-1 | Top-5 | 样本数 |", "|------|-------|-------|--------|"]
    for m in MODEL_LEVELS:
        mm = test_metrics[m]
        ls.append(f"| {m} | {mm['top1']:.2f}% | {mm['top5']:.2f}% | {mm['total']} |")
    ls += [
        "",
        "## Ablation And Training Args",
        "",
        f"- no_pfr: {ablation_flags['no_pfr']}",
        f"- no_srgp: {ablation_flags['no_srgp']}",
        f"- no_msta: {ablation_flags['no_msta']}",
        f"- no_raw_stats: {ablation_flags['no_raw_stats']}",
        f"- use_clip: {ablation_flags['use_clip']}",
        f"- no_sup: {ablation_flags['no_sup']}",
        f"- no_cons: {ablation_flags['no_cons']}",
        f"- learned_resize: {ablation_flags['learned_resize']}",
        f"- epochs: {args.epochs}",
        f"- batch_size: {args.batch_size}",
        f"- lr: {args.lr}",
        f"- head_lr: {args.head_lr}",
        f"- backbone_lr: {args.backbone_lr}",
        f"- weight_decay: {args.weight_decay}",
        f"- warmup_epochs: {args.warmup_epochs}",
        f"- stage1_epochs: {args.stage1_epochs}",
        f"- stage2_epochs: {args.stage2_epochs}",
        f"- resize_to: {args.resize_to}",
    ]
    for d in [ex, ck]:
        with open(os.path.join(d, "summary.md"), "w") as f: f.write("\n".join(ls) + "\n")
    print(f"Done! {ck}")


def main():
    p = build_parser()
    args = p.parse_args()
    main_with_args(args)


if __name__ == "__main__":
    main()
