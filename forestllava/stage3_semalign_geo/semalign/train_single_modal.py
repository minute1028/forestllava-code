"""Train single-modal ForestCLIP encoders with CLIP-style text+geo alignment.

This entrypoint intentionally mirrors the final V7 single-modal workflow:
each run trains one modality, saves metrics/summary/best_model.pth, and reports
val/test Top-1 + Top-5 for level0/family/genus/species plus candidate hierarchy
metrics.  The supervision is classic bidirectional InfoNCE between GGT-style
image+27Geo fused features and GGT-initialized text features.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
try:
    from peft import LoraConfig, get_peft_model
except Exception:  # pragma: no cover - optional dependency is present in training env
    LoraConfig = None
    get_peft_model = None
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import RandomHorizontalFlip, RandomVerticalFlip, Resize
from torchvision.transforms.functional import rotate as F_rotate
from tqdm import tqdm

from forestllava.common.data.forest_tif_dataset import DEFAULT_AUX_FIELDS, DEFAULT_LABEL_ROOT, _read_json  # noqa: E402
from third_party.geotreeclip.models import AuxiliaryEncoder, AuxiliaryNormalizer, CLIPViT224, MixedTextEncoder  # noqa: E402
from forestllava.common.data.species_profiles import enrich_text_item, load_species_profiles  # noqa: E402
from forestllava.stage1_single_modal.msi.spectral_set_encoder import (  # noqa: E402
    DEFAULT_DECUR_MSI_CKPT,
    ForestMSISpectralSetEncoder,
)
from forestllava.stage1_single_modal.optical.clip_adapter import ForestOpticalCLIPAdapter  # noqa: E402
from forestllava.stage1_single_modal.optical.convnext_nir_encoder import (  # noqa: E402
    DEFAULT_CONVNEXT_TINY_CKPT,
    ForestOpticalConvNeXtNIR,
)
from forestllava.stage1_single_modal.optical.dinov3_nir_encoder import (  # noqa: E402
    DEFAULT_DINOV3_VITL16_DIR,
    DINOV3_MODEL_NAMES,
    ForestOpticalDINOv3NIR,
)
from forestllava.stage1_single_modal.sar.encoder import DEFAULT_EFFB0_SAR_CKPT, ForestCLIPSAREncoder  # noqa: E402
from forestllava.stage3_semalign_geo.semalign import MultiPositiveInfoNCELoss  # noqa: E402
from forestllava.stage3_semalign_geo.semalign.msi import (  # noqa: E402
    ForestMSIDualPathSemCLIP,
    ForestMSISharpBroadSemCLIP,
    ForestMSISemCLIP,
)
from forestllava.stage3_semalign_geo.semalign.optical import ForestOpticalSemCLIP  # noqa: E402
from forestllava.stage3_semalign_geo.semalign.sar import ForestSARSemCLIP  # noqa: E402
from forestllava.stage3_semalign_geo.semalign.single_modal import ForestSingleModalSemCLIP  # noqa: E402

logging.getLogger("rasterio").setLevel(logging.ERROR)


MODEL_LEVELS = ["level0", "family", "genus", "species"]
CSV_LEVELS = ["level0", "level1_family", "level2_genus", "level3_species"]
MODEL_TO_CSV = dict(zip(MODEL_LEVELS, CSV_LEVELS))
CSV_TO_MODEL = dict(zip(CSV_LEVELS, MODEL_LEVELS))

DEFAULT_TRAIN_CSV = "data/forestllava_dataset/验证子数据集/validation_train_50species.csv"
DEFAULT_VAL_CSV = "data/forestllava_dataset/验证子数据集/validation_val_50species.csv"
DEFAULT_TEST_CSV = "data/forestllava_dataset/验证子数据集/validation_test_50species.csv"
DEFAULT_IMAGE_ROOT = "data/forestllava_dataset/遥感影像"
DEFAULT_CKPT_ROOT = "outputs/checkpoints/stage3/semalign/single_modal"
DEFAULT_EXP_ROOT = "outputs/experiments/stage3/semalign/single_modal"
DEFAULT_REMOTECLIP = "artifacts/pretrained/RemoteCLIP/RemoteCLIP-ViT-L-14.pt"
DEFAULT_GGT = "artifacts/pretrained/GGTClip/GGT_6M.pth"
DEFAULT_CLIP_MODEL = "artifacts/pretrained/CLIP/clip-vit-base-patch16"
DEFAULT_SPECIES_PROFILE = "data/forestllava_dataset/标签/species_profiles_50.json"
DEFAULT_CONVNEXT = DEFAULT_CONVNEXT_TINY_CKPT
DEFAULT_GGT_MSI_TEACHER_CKPT = (
    "outputs/checkpoints/stage3/semalign/ggt_msi_teacher/best_model.pth"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def serializable_config(args: argparse.Namespace) -> Dict[str, object]:
    cfg = vars(args).copy()
    cfg.pop("species_profiles", None)
    return cfg


def _unwrap_checkpoint_state(checkpoint: object) -> Mapping[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        return {}
    for key in ("model_state_dict", "state_dict", "model", "module"):
        maybe = checkpoint.get(key)
        if isinstance(maybe, Mapping):
            return {k: v for k, v in maybe.items() if isinstance(v, torch.Tensor)}
    return {k: v for k, v in checkpoint.items() if isinstance(v, torch.Tensor)}


def load_image_encoder_init(
    image_encoder: torch.nn.Module,
    checkpoint_path: str,
) -> Dict[str, object]:
    """Load a pure-image encoder checkpoint into the SemCLIP image encoder."""
    report: Dict[str, object] = {
        "enabled": bool(checkpoint_path),
        "checkpoint": checkpoint_path,
        "loaded": 0,
        "skipped": 0,
        "missing_checkpoint": False,
    }
    if not checkpoint_path:
        return report
    path = Path(checkpoint_path)
    if not path.exists():
        report["missing_checkpoint"] = True
        return report
    checkpoint = torch.load(str(path), map_location="cpu")
    state = _unwrap_checkpoint_state(checkpoint)
    own = image_encoder.state_dict()
    loadable: Dict[str, torch.Tensor] = {}
    skipped = 0
    for key, value in state.items():
        candidates = [key]
        if key.startswith("image_encoder."):
            candidates.append(key[len("image_encoder."):])
        else:
            candidates.append(f"image_encoder.{key}")
        matched = False
        for candidate in candidates:
            if candidate in own and tuple(value.shape) == tuple(own[candidate].shape):
                loadable[candidate] = value
                matched = True
                break
        if not matched:
            skipped += 1
    msg = image_encoder.load_state_dict(loadable, strict=False)
    report.update({
        "loaded": len(loadable),
        "skipped": skipped,
        "missing": len(msg.missing_keys),
        "unexpected": len(msg.unexpected_keys),
        "sample_loaded_keys": list(loadable.keys())[:12],
    })
    return report


def build_image_index(image_dir: str) -> Dict[str, str]:
    index: Dict[str, str] = {}
    if not os.path.isdir(image_dir):
        return index
    for root, _, files in os.walk(image_dir):
        for name in files:
            if not name.lower().endswith(".tif"):
                continue
            sid = name.split("_", 1)[0].strip()
            if sid and sid not in index:
                index[sid] = os.path.join(root, name)
    return index


def _safe_float(value: object) -> Optional[float]:
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class FrozenGGTMSITeacher(torch.nn.Module):
    """Frozen GGTCLIP-MSI semantic guide for MSI retrieval alignment.

    The guide mirrors the text+geo baseline geometry: 12-channel GGT visual
    branch, GGT text tower, and image-side 27Geo fusion. It is used only during
    training to provide retrieval-logit and embedding soft targets; inference
    and V0B/MoE fusion use the self MSI branch only.
    """

    def __init__(
        self,
        ggt_checkpoint_path: str,
        clip_model_name: str,
        teacher_checkpoint_path: str = "",
        local_files_only: bool = True,
        geo_fusion_mode: str = "ggt_concat",
    ):
        super().__init__()
        if geo_fusion_mode not in {"ggt_concat", "residual"}:
            raise ValueError(f"Unsupported teacher geo_fusion_mode={geo_fusion_mode}")
        self.geo_fusion_mode = geo_fusion_mode
        self.visual = CLIPViT224(
            clip_model_name=clip_model_name,
            in_channels=12,
            ggt_checkpoint_path=ggt_checkpoint_path,
            local_files_only=local_files_only,
        )
        self._maybe_apply_teacher_lora(teacher_checkpoint_path)
        self.text_encoder = MixedTextEncoder(
            clip_model_name=clip_model_name,
            sep_token=" ",
            local_files_only=local_files_only,
        )
        self.image_projection = torch.nn.Sequential(torch.nn.Linear(768, 512), torch.nn.LayerNorm(512), torch.nn.ReLU())
        self.auxiliary_normalizer = AuxiliaryNormalizer()
        self.auxiliary_encoder = AuxiliaryEncoder(hidden_dim=256, out_dim=256)
        self.aux_to_feature = torch.nn.Sequential(
            torch.nn.LayerNorm(256),
            torch.nn.Linear(256, 512),
            torch.nn.GELU(),
        )
        self.geo_fusion = torch.nn.Sequential(
            torch.nn.LayerNorm(1024),
            torch.nn.Linear(1024, 512),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 512),
            torch.nn.LayerNorm(512),
        )
        self.load_report = self._load_weights(ggt_checkpoint_path, teacher_checkpoint_path)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def _maybe_apply_teacher_lora(self, teacher_checkpoint_path: str) -> None:
        if get_peft_model is None or LoraConfig is None:
            return
        if not teacher_checkpoint_path or not os.path.exists(teacher_checkpoint_path):
            return
        ckpt = torch.load(teacher_checkpoint_path, map_location="cpu")
        state = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
        has_lora = any(isinstance(k, str) and ".lora_" in k and k.startswith("backbone.visual.") for k in state.keys())
        if not has_lora:
            return
        cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
            bias="none",
        )
        self.visual.model = get_peft_model(self.visual.model, cfg)

    def _load_base_ggt(self, checkpoint_path: str) -> Dict[str, int | str | bool]:
        report: Dict[str, int | str | bool] = {"checkpoint": checkpoint_path, "loaded": 0, "missing_checkpoint": False}
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            report["missing_checkpoint"] = True
            return report
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        own = self.state_dict()
        loadable: Dict[str, torch.Tensor] = {}
        prefix_map = {
            "text_encoder.": "text_encoder.",
            "image_projection.": "image_projection.",
            "auxiliary_encoder.": "auxiliary_encoder.",
            "aux_projection.": "aux_to_feature.",
        }
        for key, value in state.items():
            if not isinstance(value, torch.Tensor):
                continue
            target = None
            for src_prefix, dst_prefix in prefix_map.items():
                if key.startswith(src_prefix):
                    target = dst_prefix + key[len(src_prefix):]
                    break
            if target in own and tuple(own[target].shape) == tuple(value.shape):
                loadable[target] = value
        self.load_state_dict(loadable, strict=False)
        report["loaded"] = len(loadable)
        return report

    def _load_teacher_checkpoint(self, checkpoint_path: str) -> Dict[str, int | str | bool]:
        report: Dict[str, int | str | bool] = {"checkpoint": checkpoint_path, "loaded": 0, "missing_checkpoint": False}
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            report["missing_checkpoint"] = True
            return report
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
        own = self.state_dict()
        loadable: Dict[str, torch.Tensor] = {}
        prefix_map = {
            "backbone.visual.": "visual.",
            "backbone.text_encoder.": "text_encoder.",
            "backbone.image_projection.": "image_projection.",
            "auxiliary_encoder.": "auxiliary_encoder.",
            "aux_to_feature.": "aux_to_feature.",
            "geo_fusion.": "geo_fusion.",
        }
        for key, value in state.items():
            if not isinstance(value, torch.Tensor):
                continue
            target = None
            for src_prefix, dst_prefix in prefix_map.items():
                if key.startswith(src_prefix):
                    target = dst_prefix + key[len(src_prefix):]
                    break
            if target in own and tuple(own[target].shape) == tuple(value.shape):
                loadable[target] = value
        msg = self.load_state_dict(loadable, strict=False)
        report["loaded"] = len(loadable)
        report["missing_keys"] = len(msg.missing_keys)
        report["unexpected_keys"] = len(msg.unexpected_keys)
        return report

    def _load_weights(self, ggt_checkpoint_path: str, teacher_checkpoint_path: str) -> Dict[str, object]:
        base = self._load_base_ggt(ggt_checkpoint_path)
        teacher = self._load_teacher_checkpoint(teacher_checkpoint_path)
        return {"base_ggt": base, "teacher_checkpoint": teacher}

    def _encode_prompt_text(self, text_data: List[Dict[str, str]]) -> torch.Tensor:
        prompts = [
            f"A tree species of {item.get('level3_species', '')}, genus {item.get('level2_genus', '')}, "
            f"family {item.get('level1_family', '')}, belonging to {item.get('level0', '')}."
            for item in text_data
        ]
        device = next(self.text_encoder.parameters()).device
        inputs = self.text_encoder.tokenizer(prompts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = self.text_encoder.text_encoder(**inputs)
        return outputs.pooler_output

    def encode_image(self, images: torch.Tensor, aux_data: torch.Tensor, aux_mask: torch.Tensor) -> torch.Tensor:
        if images.dim() == 5:
            if images.size(1) == 1:
                images = images[:, 0]
            else:
                images = images.mean(dim=1)
        images = torch.clamp(torch.nan_to_num(images, nan=0.0, posinf=10000.0, neginf=0.0), 0.0, 10000.0) / 10000.0
        visual_feat, _ = self.visual(images)
        image_features = self.image_projection(visual_feat)
        aux_norm = self._normalize_aux_tensor(aux_data, aux_mask)
        aux_features = self.aux_to_feature(self.auxiliary_encoder(aux_norm))
        fused = self.geo_fusion(torch.cat([image_features, aux_features], dim=-1))
        valid_any = aux_mask.any(dim=1, keepdim=True)
        if self.geo_fusion_mode == "residual":
            image_features = image_features + fused * valid_any.to(fused.dtype)
        else:
            image_features = torch.where(valid_any, fused, image_features)
        return F.normalize(image_features, dim=-1)

    @staticmethod
    def _normalize_aux_tensor(aux: torch.Tensor, aux_mask: Optional[torch.Tensor]) -> torch.Tensor:
        mask = aux_mask.to(device=aux.device, dtype=torch.bool) if aux_mask is not None else torch.ones_like(aux, dtype=torch.bool)
        out = torch.zeros_like(aux)
        for j in range(aux.size(1)):
            valid = mask[:, j]
            if not valid.any():
                continue
            vals = aux[valid, j]
            lo, hi = vals.min(), vals.max()
            if torch.isclose(lo, hi):
                out[valid, j] = 0.0
            else:
                out[valid, j] = 2.0 * (vals - lo) / (hi - lo) - 1.0
        return out

    def encode_text(self, text_data: List[Dict[str, str]]) -> torch.Tensor:
        return F.normalize(self._encode_prompt_text(text_data), dim=-1)

    @torch.no_grad()
    def build_species_text_prototypes(self, text_queries: List[Dict[str, str]], batch_size: int = 128) -> torch.Tensor:
        device = next(self.parameters()).device
        feats = []
        for start in range(0, len(text_queries), batch_size):
            batch_queries = text_queries[start:start + batch_size]
            feats.append(self.encode_text(batch_queries).to(device))
        return F.normalize(torch.cat(feats, dim=0), dim=-1)

    @torch.no_grad()
    def forward(self, images: torch.Tensor, text_data: List[Dict[str, str]], aux_data: torch.Tensor, aux_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        image_z = self.encode_image(images, aux_data, aux_mask)
        text_z = self.encode_text(text_data)
        return {
            "image_feature": image_z,
            "text_feature": text_z,
            "logits": image_z @ text_z.t() / 0.07,
        }


class SingleModalSemCLIPDataset(Dataset):
    """Read one ForestCLIP modality plus hierarchy text and 27Geo auxiliary."""

    MODALITY_DIRS = {"optical": "光学", "msi": "多光谱", "sar": "SAR"}

    def __init__(
        self,
        modality: str,
        csv_path: str,
        image_root: str = DEFAULT_IMAGE_ROOT,
        label_root: str = DEFAULT_LABEL_ROOT,
        max_samples: Optional[int] = None,
        input_size: int = 224,
        training: bool = False,
        image_index: Optional[Dict[str, str]] = None,
        species_profiles: Optional[Mapping[str, object]] = None,
    ):
        if modality not in self.MODALITY_DIRS:
            raise ValueError(f"Unsupported modality={modality}")
        self.modality = modality
        self.csv_path = csv_path
        self.image_root = image_root
        self.label_root = label_root
        self.input_size = int(input_size)
        self.training = training
        self.species_profiles = species_profiles or {}
        self.image_dir = os.path.join(image_root, self.MODALITY_DIRS[modality])
        self.image_index = image_index if image_index is not None else build_image_index(self.image_dir)
        self.resize = Resize((input_size, input_size), antialias=True)
        self.flip_h = RandomHorizontalFlip(p=0.3)
        self.flip_v = RandomVerticalFlip(p=0.3)
        self.samples = self._build_samples(max_samples)

    def _build_samples(self, max_samples: Optional[int]) -> List[Dict[str, object]]:
        samples: List[Dict[str, object]] = []
        with open(self.csv_path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                sid = str(row.get("sample_id", "")).strip()
                if not sid:
                    continue
                if str(row.get("is_valid", "true")).strip().lower() not in {"true", ""}:
                    continue
                image_path = self.image_index.get(sid)
                if image_path is None:
                    continue
                text_path = os.path.join(self.label_root, f"{sid}.text.json")
                aux_path = os.path.join(self.label_root, f"{sid}.auxiliary.json")
                if not os.path.exists(text_path) or not os.path.exists(aux_path):
                    continue
                samples.append({
                    "sample_id": sid,
                    "image_path": image_path,
                    "text_path": text_path,
                    "aux_path": aux_path,
                    "csv_row": row,
                })
                if max_samples is not None and len(samples) >= max_samples:
                    break
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: str) -> torch.Tensor:
        with rasterio.open(path) as src:
            if self.modality == "optical":
                img = src.read([1, 2, 3, 4]).astype(np.float32)
                img = np.clip(img / 255.0, 0.0, 1.0)
                tensor = self.resize(torch.from_numpy(img))
                if self.training:
                    k = torch.randint(0, 4, ()).item()
                    if k:
                        tensor = F_rotate(tensor, k * 90)
                    tensor = self.flip_h(tensor)
                    tensor = self.flip_v(tensor)
                    rgb = tensor[:3]
                    brightness = torch.empty(1).uniform_(0.9, 1.1).item()
                    contrast = torch.empty(1).uniform_(0.95, 1.05).item()
                    mean_rgb = rgb.mean()
                    tensor[:3] = torch.clamp(((rgb - mean_rgb) * contrast + mean_rgb) * brightness, 0.0, 1.0)
                return tensor
            if self.modality == "sar":
                img = src.read([1, 2]).astype(np.float32)
                return torch.from_numpy(img).unsqueeze(0)
            img = src.read().astype(np.float32)
            return torch.from_numpy(img).unsqueeze(0)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sample = self.samples[idx]
        row = sample["csv_row"]
        text_json = _read_json(str(sample["text_path"]))
        text_data = {
            key: str(text_json.get(key, row.get(key, ""))).strip()
            for key in CSV_LEVELS
        }
        for key in ("location", "growth_form", "country_code", "species_key"):
            if str(row.get(key, "")).strip():
                text_data[key] = str(row.get(key, "")).strip()
        text_data = enrich_text_item(text_data, self.species_profiles)
        aux_json = _read_json(str(sample["aux_path"])).copy()
        aux_values = []
        aux_mask = []
        for field in DEFAULT_AUX_FIELDS:
            value = _safe_float(aux_json.get(field))
            if value is None and field in {"longitude", "latitude"}:
                value = _safe_float(row.get(field))
            if value is None:
                aux_values.append(0.0)
                aux_mask.append(False)
            else:
                aux_values.append(float(value))
                aux_mask.append(True)
        return {
            "sample_id": sample["sample_id"],
            "image": self._load_image(str(sample["image_path"])),
            "text_data": text_data,
            "auxiliary_data": torch.tensor(aux_values, dtype=torch.float32),
            "aux_mask": torch.tensor(aux_mask, dtype=torch.bool),
            "csv_row": row,
        }


def collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "sample_id": [str(x["sample_id"]) for x in batch],
        "images": torch.stack([x["image"] for x in batch], dim=0),
        "text_data": [x["text_data"] for x in batch],
        "auxiliary_data": torch.stack([x["auxiliary_data"] for x in batch], dim=0),
        "aux_mask": torch.stack([x["aux_mask"] for x in batch], dim=0),
        "csv_rows": [x["csv_row"] for x in batch],
    }


def build_text_queries(dataset: SingleModalSemCLIPDataset) -> List[Dict[str, str]]:
    seen = set()
    queries: List[Dict[str, str]] = []
    for sample in dataset.samples:
        row = sample["csv_row"]
        item = {key: str(row.get(key, "")).strip() for key in CSV_LEVELS}
        for extra in ("location", "growth_form", "country_code", "species_key"):
            if str(row.get(extra, "")).strip():
                item[extra] = str(row.get(extra, "")).strip()
        item = enrich_text_item(item, dataset.species_profiles)
        key = tuple(item[k] for k in CSV_LEVELS)
        if key in seen:
            continue
        seen.add(key)
        queries.append(item)
    return queries


def build_label_mappings(text_queries: List[Dict[str, str]]) -> Dict[str, OrderedDict]:
    mappings = {level: OrderedDict() for level in MODEL_LEVELS}
    for item in text_queries:
        for model_key, csv_key in MODEL_TO_CSV.items():
            name = str(item.get(csv_key, "")).strip()
            if name and name not in mappings[model_key]:
                mappings[model_key][name] = len(mappings[model_key])
    return mappings


def labels_from_text(text_data: List[Dict[str, str]], mappings: Mapping[str, Mapping[str, int]], device: torch.device) -> Dict[str, torch.Tensor]:
    labels = {}
    for model_key, csv_key in MODEL_TO_CSV.items():
        labels[model_key] = torch.tensor(
            [mappings[model_key].get(str(item.get(csv_key, "")).strip(), 0) for item in text_data],
            dtype=torch.long,
            device=device,
        )
    return labels


def build_species_hierarchy_maps(text_queries: List[Dict[str, str]], mappings: Mapping[str, Mapping[str, int]]) -> Dict[str, torch.Tensor]:
    maps = {
        "species_to_genus": torch.full((len(mappings["species"]),), -1, dtype=torch.long),
        "species_to_family": torch.full((len(mappings["species"]),), -1, dtype=torch.long),
        "species_to_level0": torch.full((len(mappings["species"]),), -1, dtype=torch.long),
    }
    for item in text_queries:
        species = str(item.get("level3_species", "")).strip()
        genus = str(item.get("level2_genus", "")).strip()
        family = str(item.get("level1_family", "")).strip()
        level0 = str(item.get("level0", "")).strip()
        if species not in mappings["species"]:
            continue
        idx = mappings["species"][species]
        maps["species_to_genus"][idx] = mappings["genus"].get(genus, -1)
        maps["species_to_family"][idx] = mappings["family"].get(family, -1)
        maps["species_to_level0"][idx] = mappings["level0"].get(level0, -1)
    return maps


def finalize_level_metrics(bucket: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, float]]:
    return {
        level: {
            "top1": round(100.0 * item["correct1"] / max(1, item["total"]), 2),
            "top5": round(100.0 * item["correct5"] / max(1, item["total"]), 2),
            "total": item["total"],
        }
        for level, item in bucket.items()
    }


def update_species_derived_metrics(
    logits: torch.Tensor,
    labels: Mapping[str, torch.Tensor],
    level_bucket: Dict[str, Dict[str, int]],
    cand_bucket: Dict[str, int],
    hierarchy_maps: Mapping[str, torch.Tensor],
) -> None:
    """Update formal hierarchy metrics by mapping species retrieval to higher levels."""
    topk = logits.topk(min(5, logits.size(1)), dim=1).indices
    pred = topk[:, 0]
    species_target = labels["species"]
    device = logits.device
    s2g = hierarchy_maps["species_to_genus"].to(device)
    s2f = hierarchy_maps["species_to_family"].to(device)
    s2l0 = hierarchy_maps["species_to_level0"].to(device)
    pred_by_level = {
        "species": pred,
        "genus": s2g[pred],
        "family": s2f[pred],
        "level0": s2l0[pred],
    }
    topk_by_level = {
        "species": topk,
        "genus": s2g[topk],
        "family": s2f[topk],
        "level0": s2l0[topk],
    }
    for level in MODEL_LEVELS:
        target = labels[level]
        bucket = level_bucket[level]
        bucket["correct1"] += (pred_by_level[level] == target).sum().item()
        bucket["correct5"] += (topk_by_level[level] == target.unsqueeze(1)).any(dim=1).sum().item()
        bucket["total"] += target.numel()

    correct = pred == species_target
    top5_hit = (topk == species_target.unsqueeze(1)).any(dim=1)
    ranks = logits.argsort(dim=1, descending=True).eq(species_target.unsqueeze(1)).float().argmax(dim=1) + 1
    wrong = ~correct
    cand_bucket["species_total"] += species_target.numel()
    cand_bucket["species_top1_correct"] += correct.sum().item()
    cand_bucket["species_top5_correct"] += top5_hit.sum().item()
    cand_bucket["reciprocal_rank_sum"] += (1.0 / ranks.float()).sum().item()
    cand_bucket["wrong_species_total"] += wrong.sum().item()
    cand_bucket["wrong_same_genus"] += ((s2g[pred] == labels["genus"]) & wrong).sum().item()
    cand_bucket["wrong_same_family"] += ((s2f[pred] == labels["family"]) & wrong).sum().item()
    cand_bucket["wrong_same_level0"] += ((s2l0[pred] == labels["level0"]) & wrong).sum().item()
    cand_bucket["top5_contains_same_genus"] += (s2g[topk] == labels["genus"].unsqueeze(1)).any(dim=1).sum().item()
    cand_bucket["top5_contains_same_family"] += (s2f[topk] == labels["family"].unsqueeze(1)).any(dim=1).sum().item()
    cand_bucket["top5_contains_same_level0"] += (s2l0[topk] == labels["level0"].unsqueeze(1)).any(dim=1).sum().item()


def finalize_candidate_metrics(bucket: Dict[str, int]) -> Dict[str, float]:
    total = max(1, bucket["species_total"])
    wrong_total = max(1, bucket["wrong_species_total"])
    return {
        "species_top1": round(100.0 * bucket["species_top1_correct"] / total, 2),
        "species_top5": round(100.0 * bucket["species_top5_correct"] / total, 2),
        "mrr": round(bucket["reciprocal_rank_sum"] / total, 4),
        "wrong_species_total": bucket["wrong_species_total"],
        "wrong_same_genus": round(100.0 * bucket["wrong_same_genus"] / wrong_total, 2),
        "wrong_same_family": round(100.0 * bucket["wrong_same_family"] / wrong_total, 2),
        "wrong_same_level0": round(100.0 * bucket["wrong_same_level0"] / wrong_total, 2),
        "top5_contains_same_genus": round(100.0 * bucket["top5_contains_same_genus"] / total, 2),
        "top5_contains_same_family": round(100.0 * bucket["top5_contains_same_family"] / total, 2),
        "top5_contains_same_level0": round(100.0 * bucket["top5_contains_same_level0"] / total, 2),
    }


def build_class_aux_prototypes(
    dataset: SingleModalSemCLIPDataset,
    text_queries: List[Dict[str, str]],
    mappings: Mapping[str, Mapping[str, int]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    sums = torch.zeros(len(mappings["species"]), len(DEFAULT_AUX_FIELDS), dtype=torch.float32)
    masks = torch.zeros_like(sums, dtype=torch.float32)
    counts = torch.zeros(len(mappings["species"]), 1, dtype=torch.float32)
    for sample in dataset.samples:
        row = sample["csv_row"]
        species = str(row.get("level3_species", "")).strip()
        if species not in mappings["species"]:
            continue
        sp_idx = mappings["species"][species]
        aux_json = _read_json(str(sample["aux_path"])).copy()
        aux_values = []
        aux_mask_values = []
        for field in DEFAULT_AUX_FIELDS:
            value = _safe_float(aux_json.get(field))
            if value is None and field in {"longitude", "latitude"}:
                value = _safe_float(row.get(field))
            if value is None:
                aux_values.append(0.0)
                aux_mask_values.append(False)
            else:
                aux_values.append(float(value))
                aux_mask_values.append(True)
        aux = torch.tensor(aux_values, dtype=torch.float32)
        aux_mask = torch.tensor(aux_mask_values, dtype=torch.float32)
        sums[sp_idx] += aux * aux_mask
        masks[sp_idx] += aux_mask
        counts[sp_idx] += 1.0
    aux_proto = sums / masks.clamp_min(1.0)
    aux_mask_proto = masks > 0
    for i, query in enumerate(text_queries):
        species = str(query.get("level3_species", "")).strip()
        sp_idx = mappings["species"].get(species, i)
        if counts[sp_idx].item() == 0:
            aux_mask_proto[sp_idx] = False
    return aux_proto, aux_mask_proto


def make_level_queries(text_queries: List[Dict[str, str]], mappings: Mapping[str, Mapping[str, int]]) -> Dict[str, List[Dict[str, str]]]:
    output: Dict[str, List[Dict[str, str]]] = {}
    for level in MODEL_LEVELS:
        csv_key = MODEL_TO_CSV[level]
        queries = [None] * len(mappings[level])
        exemplar = {}
        for item in text_queries:
            name = str(item.get(csv_key, "")).strip()
            if name in mappings[level] and exemplar.get(name) is None:
                exemplar[name] = item
        for name, idx in mappings[level].items():
            item = dict(exemplar.get(name, {}))
            if level == "level0":
                queries[idx] = {"level0": name, "level1_family": "", "level2_genus": "", "level3_species": ""}
            elif level == "family":
                queries[idx] = {"level0": item.get("level0", ""), "level1_family": name, "level2_genus": "", "level3_species": ""}
            elif level == "genus":
                queries[idx] = {
                    "level0": item.get("level0", ""),
                    "level1_family": item.get("level1_family", ""),
                    "level2_genus": name,
                    "level3_species": "",
                }
            else:
                queries[idx] = item
        output[level] = queries  # type: ignore[assignment]
    return output


@torch.no_grad()
def build_context_prototypes(
    model: ForestSingleModalSemCLIP,
    text_queries: List[Dict[str, str]],
    train_ds: SingleModalSemCLIPDataset,
    mappings: Mapping[str, Mapping[str, int]],
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    model.eval()
    level_queries = make_level_queries(text_queries, mappings)
    species_aux, species_aux_mask = build_class_aux_prototypes(train_ds, text_queries, mappings)
    prototypes: Dict[str, torch.Tensor] = {}
    for level, queries in level_queries.items():
        feats = []
        for start in range(0, len(queries), batch_size):
            batch_queries = queries[start:start + batch_size]
            if level == "species":
                aux = species_aux[start:start + len(batch_queries)].to(device)
                mask = species_aux_mask[start:start + len(batch_queries)].to(device)
            else:
                aux = torch.zeros(len(batch_queries), len(DEFAULT_AUX_FIELDS), device=device)
                mask = torch.zeros_like(aux, dtype=torch.bool)
            feats.append(model.encode_context(batch_queries, aux, mask).detach())
        prototypes[level] = torch.cat(feats, dim=0)
    return prototypes


@torch.no_grad()
def evaluate(
    model: ForestSingleModalSemCLIP,
    loader: DataLoader,
    prototypes: Mapping[str, torch.Tensor],
    mappings: Mapping[str, Mapping[str, int]],
    hierarchy_maps: Mapping[str, torch.Tensor],
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, object]:
    model.eval()
    sources = ("retrieval", "calibrated")
    level_buckets = {
        source: {level: {"correct1": 0, "correct5": 0, "total": 0} for level in MODEL_LEVELS}
        for source in sources
    }
    independent_level_buckets = {
        source: {level: {"correct1": 0, "correct5": 0, "total": 0} for level in MODEL_LEVELS}
        for source in sources
    }

    def new_cand() -> Dict[str, int]:
        return {
            "species_total": 0,
            "species_top1_correct": 0,
            "species_top5_correct": 0,
            "reciprocal_rank_sum": 0.0,
            "wrong_species_total": 0,
            "wrong_same_genus": 0,
            "wrong_same_family": 0,
            "wrong_same_level0": 0,
            "top5_contains_same_genus": 0,
            "top5_contains_same_family": 0,
            "top5_contains_same_level0": 0,
        }

    cand_buckets = {source: new_cand() for source in sources}
    def update_independent_source(source: str, level: str, logits: torch.Tensor, labels: Mapping[str, torch.Tensor]) -> None:
        topk = logits.topk(min(5, logits.size(1)), dim=1).indices
        pred = topk[:, 0]
        target = labels[level]
        bucket = independent_level_buckets[source][level]
        bucket["correct1"] += (pred == target).sum().item()
        bucket["correct5"] += (topk == target.unsqueeze(1)).any(dim=1).sum().item()
        bucket["total"] += target.numel()

    for batch in tqdm(loader, desc="Eval", leave=False):
        images = batch["images"].to(device=device, dtype=torch.float32)
        aux = batch["auxiliary_data"].to(device=device, dtype=torch.float32)
        aux_mask = batch["aux_mask"].to(device=device, dtype=torch.bool)
        labels = labels_from_text(batch["text_data"], mappings, device)
        image_z, encoder_out = model.encode_image_with_output(
            images,
            geo=aux if not getattr(model, "disable_image_geo_fusion", False) else None,
            geo_mask=aux_mask,
            encoder_geo=aux if args.use_encoder_geo else None,
            encoder_geo_mask=aux_mask if args.use_encoder_geo else None,
            species_prototypes=prototypes.get("species") if args.msi_branch_gate_mode == "prototype_confidence" else None,
        )
        calibrated_logits = model.classify_image(image_z)

        species_proto = prototypes["species"].to(device)
        retrieval_species_logits = model.retrieval_logits(image_z, encoder_out, species_proto)
        update_species_derived_metrics(
            retrieval_species_logits,
            labels,
            level_buckets["retrieval"],
            cand_buckets["retrieval"],
            hierarchy_maps,
        )
        update_species_derived_metrics(
            calibrated_logits["species"].float(),
            labels,
            level_buckets["calibrated"],
            cand_buckets["calibrated"],
            hierarchy_maps,
        )
        for level in MODEL_LEVELS:
            proto = prototypes[level].to(device)
            update_independent_source("retrieval", level, model.retrieval_logits(image_z, encoder_out, proto), labels)
            update_independent_source("calibrated", level, calibrated_logits[level].float(), labels)

    retrieval = {
        "levels": finalize_level_metrics(level_buckets["retrieval"]),
        "candidate_hierarchy": finalize_candidate_metrics(cand_buckets["retrieval"]),
        "independent_level_retrieval": finalize_level_metrics(independent_level_buckets["retrieval"]),
    }
    calibrated = {
        "levels": finalize_level_metrics(level_buckets["calibrated"]),
        "candidate_hierarchy": finalize_candidate_metrics(cand_buckets["calibrated"]),
        "independent_level_retrieval": finalize_level_metrics(independent_level_buckets["calibrated"]),
    }
    return {
        "levels": retrieval["levels"],
        "candidate_hierarchy": retrieval["candidate_hierarchy"],
        "independent_level_retrieval": retrieval["independent_level_retrieval"],
        "retrieval": retrieval,
        "calibrated": calibrated,
    }


@torch.no_grad()
def export_no_geo_semantic_features(
    model,
    dataset: SingleModalSemCLIPDataset,
    prototypes: Mapping[str, torch.Tensor],
    device: torch.device,
    args: argparse.Namespace,
    output_path: str,
    source_checkpoint: str,
) -> None:
    """Export deterministic text-aligned visual features for independent Geo fusion."""
    from forestllava.stage3_semalign_geo.geo.feature_cache import save_semantic_feature_export

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )
    previous_training = dataset.training
    dataset.training = False
    sample_ids, features = [], []
    model.eval()
    try:
        for batch in tqdm(loader, desc="Export semantic", leave=False):
            images = batch["images"].to(device=device, dtype=torch.float32)
            aux = batch["auxiliary_data"].to(device=device, dtype=torch.float32)
            aux_mask = batch["aux_mask"].to(device=device, dtype=torch.bool)
            image_z, _ = model.encode_image_with_output(
                images,
                geo=None,
                geo_mask=None,
                encoder_geo=None,
                encoder_geo_mask=None,
                species_prototypes=None,
            )
            if image_z.ndim != 2 or image_z.size(1) != 512:
                raise RuntimeError(f"Single-modal SemAlign export requires [B, 512], got {tuple(image_z.shape)}")
            sample_ids.extend(map(str, batch["sample_id"]))
            features.append(image_z.detach().cpu())
    finally:
        dataset.training = previous_training

    text_space_id = (
        f"frozen_GGT_6M:{args.text_context_mode}:"
        f"taxonomy={args.taxonomy_weight}:description={args.description_weight}"
    )
    save_semantic_feature_export(
        output_path,
        sample_ids=sample_ids,
        visual_features=torch.cat(features, dim=0),
        text_prototypes=prototypes["species"],
        visual_source=f"SemAlign-{args.modality}",
        text_space_id=text_space_id,
        source_checkpoint=source_checkpoint,
        split_csv=dataset.csv_path,
    )


def compute_hce_loss(
    logits: Mapping[str, torch.Tensor],
    labels: Mapping[str, torch.Tensor],
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    losses = [
        F.cross_entropy(logits[level].float(), labels[level], label_smoothing=label_smoothing)
        for level in MODEL_LEVELS
    ]
    return sum(losses) / len(losses)


def _parse_rank_sharp_scopes(scopes: str, weights: str) -> List[Tuple[str, float]]:
    names = [x.strip().lower() for x in str(scopes or "").split(",") if x.strip()]
    raw_weights = [x.strip() for x in str(weights or "").split(",") if x.strip()]
    parsed_weights: List[float] = []
    for value in raw_weights:
        try:
            parsed_weights.append(float(value))
        except ValueError:
            parsed_weights.append(1.0)
    out: List[Tuple[str, float]] = []
    for idx, name in enumerate(names):
        if name not in {"topk", "genus", "family", "level0", "global"}:
            continue
        weight = parsed_weights[idx] if idx < len(parsed_weights) else 1.0
        if weight > 0:
            out.append((name, weight))
    return out


def _default_rank_scopes_for_objective(objective: str) -> List[Tuple[str, float]]:
    if objective in {"msi_species_topk", "msi_late_topk", "msi_late_top1_topk_guard"}:
        # MSI Top-5 is the bottleneck.  Keep the auxiliary rank signal focused
        # on true-species candidate coverage instead of sparse genus/family
        # relations in the 50-class subset.
        return [("topk", 1.0)]
    if objective in {"msi_late_top1_hier_guard", "msi_spectral_top1_hier_guard", "msi_listwise_hier_guard"}:
        # MSI already has acceptable Top-1. Preserve the spectral-main choice,
        # then spend most rank signal on Top-5 and genus/family coverage.
        return [("topk", 1.0), ("genus", 0.30), ("family", 0.25), ("level0", 0.06)]
    if objective in {"msi_top1_topk_guard", "msi_late_top1_topk_guard"}:
        # MSI needs candidate coverage, but pure Top-K coverage can trade away
        # Top-1.  The objective combines a true-species Top-K barrier with a
        # weak hardest-negative guard.
        return [("topk", 1.0)]
    if objective == "msi_hier_topk":
        # MSI errors are often semantically near but species-ambiguous.  Keep the
        # true species near Top-5 while making genus/family neighbors competitive.
        return [("topk", 1.0), ("genus", 0.25), ("family", 0.35)]
    if objective in {"sar_stable_topk", "sar_listwise_topk_guard"}:
        # SAR is weak and coarse.  A light Top-K boundary term is safer than
        # trying to force fine genus/species hierarchy from noisy scattering.
        return [("topk", 1.0), ("family", 0.15), ("level0", 0.10)]
    return []


def _smooth_rank_margin(delta: torch.Tensor, tau: float) -> torch.Tensor:
    if delta.numel() == 0:
        return delta.new_tensor(0.0)
    if tau <= 0:
        return F.relu(delta).mean()
    return (F.softplus(delta / tau) * tau).mean()


def _weighted_smooth_rank_margin(delta: torch.Tensor, tau: float, weights: torch.Tensor) -> torch.Tensor:
    if delta.numel() == 0:
        return delta.new_tensor(0.0)
    if tau <= 0:
        values = F.relu(delta)
    else:
        values = F.softplus(delta / tau) * tau
    weights = weights.to(device=values.device, dtype=values.dtype).clamp_min(0.0)
    return (values * weights).sum() / weights.sum().clamp_min(1e-6)


def _apply_aux_loss_transform(loss: torch.Tensor, transform: str = "none", tau: float = 0.10) -> torch.Tensor:
    """Nonlinear auxiliary transform used to keep rank/anchor losses subordinate to InfoNCE."""
    mode = str(transform or "none").lower()
    if mode in {"", "none", "identity"}:
        return loss
    tau_t = loss.new_tensor(max(float(tau), 1e-6))
    positive = loss.clamp_min(0.0)
    if mode == "log1p":
        return tau_t * torch.log1p(positive / tau_t)
    if mode == "sqrt":
        return torch.sqrt(positive + tau_t * tau_t) - tau_t
    if mode == "square":
        return positive.pow(2) / tau_t
    if mode == "square_log1p":
        base = torch.log1p(positive / tau_t)
        return tau_t * base.pow(2)
    raise ValueError(f"Unsupported aux loss transform={transform}")


def _listwise_hierarchy_coverage_loss(
    scores: torch.Tensor,
    labels: Mapping[str, torch.Tensor],
    hierarchy_maps: Mapping[str, torch.Tensor],
    score_scale: float,
    temperature: float,
    scopes: List[Tuple[str, float]],
) -> torch.Tensor:
    """List-wise hierarchy ranking: reserve probability mass for true/near-taxonomy candidates.

    The term is intentionally soft. It does not force a hard Top-1 change; it
    asks the prototype distribution to allocate enough list-wise mass to the
    true species and, for MSI, nearby genus/family candidates.
    """
    if scores.numel() == 0:
        return scores.new_tensor(0.0)
    temp = max(float(temperature), 1e-6)
    logits = scores * float(score_scale) / temp
    log_probs = F.log_softmax(logits, dim=-1)
    species = labels["species"]
    class_ids = torch.arange(scores.size(1), device=scores.device).view(1, -1)
    losses: List[torch.Tensor] = []
    denom = scores.new_tensor(0.0)
    scope_to_map = {
        "genus": ("species_to_genus", "genus"),
        "family": ("species_to_family", "family"),
        "level0": ("species_to_level0", "level0"),
    }
    for scope, raw_weight in scopes:
        weight = scores.new_tensor(float(raw_weight))
        if weight <= 0:
            continue
        if scope in {"topk", "global"}:
            losses.append(weight * F.nll_loss(log_probs, species))
            denom = denom + weight
            continue
        if scope not in scope_to_map:
            continue
        map_key, label_key = scope_to_map[scope]
        class_to_level = hierarchy_maps[map_key].to(scores.device)
        related = class_to_level.view(1, -1).eq(labels[label_key].view(-1, 1))
        related = related | class_ids.eq(species.view(-1, 1))
        if not related.any(dim=1).any():
            continue
        related_log_mass = torch.logsumexp(log_probs.masked_fill(~related, float("-inf")), dim=-1)
        valid = torch.isfinite(related_log_mass)
        if not valid.any():
            continue
        losses.append(weight * (-related_log_mass[valid].mean()))
        denom = denom + weight
    if not losses:
        return scores.new_tensor(0.0)
    return sum(losses) / denom.clamp_min(1e-6)


def _finite_mean(values: torch.Tensor, finite: torch.Tensor) -> torch.Tensor:
    return torch.where(finite, values, values.new_zeros(())).sum(dim=1) / finite.sum(dim=1).clamp_min(1)


def _last_finite_topk(values: torch.Tensor, finite: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    counts = finite.sum(dim=1)
    valid = counts > 0
    safe_idx = counts.clamp_min(1).clamp_max(values.size(1)).sub(1).long()
    barrier = values.gather(1, safe_idx.view(-1, 1)).squeeze(1)
    valid = valid & torch.isfinite(barrier)
    return barrier, valid


def _rank_weight_from_gap(
    raw_gap: torch.Tensor,
    args: argparse.Namespace,
    score_scale: float,
) -> torch.Tensor:
    center = float(getattr(args, "rank_adaptive_center", 0.30)) * score_scale
    width = max(float(getattr(args, "rank_adaptive_width", 0.25)) * score_scale, 1e-6)
    floor = float(getattr(args, "rank_adaptive_min_weight", 0.25))
    return floor + (1.0 - floor) * torch.exp(-((raw_gap - center) / width).pow(2))


def _effective_rank_topk(args: argparse.Namespace, num_classes: int) -> int:
    """Resolve rank Top-K; non-positive values enable class-count adaptation."""
    requested = int(getattr(args, "rank_sharp_topk", 5))
    if requested > 0:
        return max(1, min(requested, max(1, int(num_classes))))
    ratio = float(getattr(args, "rank_dynamic_topk_ratio", 0.025))
    minimum = int(getattr(args, "rank_dynamic_topk_min", 5))
    maximum = int(getattr(args, "rank_dynamic_topk_max", 8))
    dynamic = round(max(1, int(num_classes)) * max(ratio, 0.0))
    return max(1, min(maximum, max(minimum, dynamic), max(1, int(num_classes))))


def taxonomy_aware_rank_sharp_loss(
    image_z: torch.Tensor,
    species_prototypes: torch.Tensor,
    labels: Mapping[str, torch.Tensor],
    hierarchy_maps: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
    epoch: int = 0,
    score_override: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Auxiliary taxonomy-aware retrieval ranking.

    Default objective is ``true_topk_coverage``: InfoNCE remains responsible
    for Top-1, while this term only fires when the true species is outside, or
    too close to the edge of, the Top-K retrieval candidate set.  MSI/SAR add
    modality-adaptive variants that keep this Top-K contract but use weaker
    hierarchy coverage terms instead of optical-style sharpening.

    Inputs:
      image_z: [B, D] normalized image embeddings
      species_prototypes: [C, D] normalized species text/geo prototypes
      labels: batch hierarchy labels
      epoch: current epoch (used for margin curriculum)
    Output:
      scalar loss term (to be scaled by rank_sharp_weight).
    """
    if args.rank_sharp_weight <= 0 or species_prototypes.numel() == 0:
        return image_z.new_tensor(0.0)
    start_epoch = max(0, int(getattr(args, "rank_sharp_start_epoch", 3)))
    if epoch < start_epoch:
        return image_z.new_tensor(0.0)
    objective = str(getattr(args, "rank_objective", "true_topk_coverage")).lower()
    scopes = _parse_rank_sharp_scopes(args.rank_sharp_scopes, args.rank_sharp_scope_weights)
    if not scopes:
        scopes = _default_rank_scopes_for_objective(objective)
    if not scopes:
        return image_z.new_tensor(0.0)

    prototypes = F.normalize(species_prototypes.to(device=image_z.device, dtype=image_z.dtype), dim=-1)
    if score_override is not None:
        scores = score_override.to(device=image_z.device, dtype=image_z.dtype)
    else:
        scores = F.normalize(image_z, dim=-1) @ prototypes.t()
    species_labels = labels["species"]
    pos_scores = scores.gather(1, species_labels.view(-1, 1)).squeeze(1)

    class_ids = torch.arange(scores.size(1), device=image_z.device).view(1, -1)
    not_self = class_ids.ne(species_labels.view(-1, 1))
    losses = []
    weighted_count = image_z.new_tensor(0.0)
    topk = _effective_rank_topk(args, scores.size(1))
    tau = float(getattr(args, "rank_sharp_softplus_tau", 0.02))
    score_scale = float(getattr(args, "rank_sharp_score_scale", 10.0))

    # ---- margin curriculum ----
    base_margin = float(args.rank_sharp_margin)
    curriculum_epochs = max(1, int(getattr(args, "rank_sharp_curriculum_epochs", 10)))
    progress = max(0.0, min(1.0, (epoch - start_epoch) / max(1, curriculum_epochs)))
    current_margin = base_margin * progress

    if objective in {"true_topk_coverage", "msi_species_topk", "msi_late_topk"}:
        scaled_scores = scores * score_scale
        scaled_pos_scores = pos_scores * score_scale
        scaled_margin = current_margin * score_scale
        scaled_tau = tau * score_scale
        valid_rows = not_self.any(dim=1)
        if not valid_rows.any():
            return image_z.new_tensor(0.0)
        k = min(topk, max(1, scores.size(1) - 1))
        masked_scores = scaled_scores.masked_fill(~not_self, float("-inf"))
        hard_values = masked_scores[valid_rows].topk(k, dim=1).values
        finite = torch.isfinite(hard_values)
        topk_barrier, barrier_valid = _last_finite_topk(hard_values, finite)
        if not barrier_valid.any():
            return image_z.new_tensor(0.0)
        delta = topk_barrier[barrier_valid] + scaled_margin - scaled_pos_scores[valid_rows][barrier_valid]
        active = delta > 0
        if not active.any():
            return image_z.new_tensor(0.0)
        active_delta = delta[active]
        if bool(getattr(args, "rank_adaptive_hardness", False)):
            # Weak modalities such as SAR should not spend most of their rank
            # signal on hopeless outliers.  Emphasize near-boundary samples
            # where pushing the true class into Top-K is realistically useful.
            raw_gap = (
                topk_barrier[barrier_valid][active]
                - scaled_pos_scores[valid_rows][barrier_valid][active]
            )
            hardness = _rank_weight_from_gap(raw_gap, args, score_scale)
            return _weighted_smooth_rank_margin(active_delta, scaled_tau, hardness)
        return _smooth_rank_margin(active_delta, scaled_tau)

    if objective in {"msi_top1_topk_guard", "msi_late_top1_topk_guard"}:
        scaled_scores = scores * score_scale
        scaled_pos_scores = pos_scores * score_scale
        scaled_margin = current_margin * score_scale
        scaled_tau = tau * score_scale
        valid_rows = not_self.any(dim=1)
        if not valid_rows.any():
            return image_z.new_tensor(0.0)
        k = min(topk, max(1, scores.size(1) - 1))
        masked_scores = scaled_scores.masked_fill(~not_self, float("-inf"))
        neg_values = masked_scores[valid_rows].topk(k, dim=1).values
        finite = torch.isfinite(neg_values)
        topk_barrier, barrier_valid = _last_finite_topk(neg_values, finite)
        if not barrier_valid.any():
            return image_z.new_tensor(0.0)
        pos_valid = scaled_pos_scores[valid_rows][barrier_valid]
        topk_delta = topk_barrier[barrier_valid] + scaled_margin - pos_valid
        topk_active = topk_delta > 0
        if topk_active.any():
            if bool(getattr(args, "rank_adaptive_hardness", False)):
                raw_gap = topk_barrier[barrier_valid][topk_active] - pos_valid[topk_active]
                topk_loss = _weighted_smooth_rank_margin(
                    topk_delta[topk_active],
                    scaled_tau,
                    _rank_weight_from_gap(raw_gap, args, score_scale),
                )
            else:
                topk_loss = _smooth_rank_margin(topk_delta[topk_active], scaled_tau)
        else:
            topk_loss = image_z.new_tensor(0.0)

        top1_weight = float(getattr(args, "rank_top1_guard_weight", 0.25))
        if top1_weight <= 0.0:
            return topk_loss
        top1_margin = float(getattr(args, "rank_top1_guard_margin", 0.01)) * score_scale
        hardest_neg = neg_values[:, 0]
        hardest_valid = torch.isfinite(hardest_neg)
        if not hardest_valid.any():
            return topk_loss
        pos_top1 = scaled_pos_scores[valid_rows][hardest_valid]
        top1_delta = hardest_neg[hardest_valid] + top1_margin - pos_top1
        top1_active = top1_delta > 0
        if not top1_active.any():
            return topk_loss
        top1_loss = _smooth_rank_margin(top1_delta[top1_active], scaled_tau)
        return (topk_loss + image_z.new_tensor(top1_weight) * top1_loss) / (1.0 + top1_weight)

    scope_to_map = {
        "genus":   ("species_to_genus",   "genus"),
        "family":  ("species_to_family",  "family"),
        "level0":  ("species_to_level0",  "level0"),
    }
    if objective in {"msi_hier_topk", "sar_stable_topk", "msi_late_top1_hier_guard", "msi_spectral_top1_hier_guard", "msi_listwise_hier_guard", "sar_listwise_topk_guard"}:
        scaled_scores = scores * score_scale
        scaled_pos_scores = pos_scores * score_scale
        scaled_margin = current_margin * score_scale
        scaled_tau = tau * score_scale
        for scope, scope_weight in scopes:
            if scope in {"global", "topk"}:
                mask = not_self
                valid_rows = mask.any(dim=1)
                if not valid_rows.any():
                    continue
                k = min(topk, max(1, scores.size(1) - 1))
                hard_values = scaled_scores.masked_fill(~mask, float("-inf"))[valid_rows].topk(k, dim=1).values
                finite = torch.isfinite(hard_values)
                topk_barrier, barrier_valid = _last_finite_topk(hard_values, finite)
                if not barrier_valid.any():
                    continue
                raw_gap = topk_barrier[barrier_valid] - scaled_pos_scores[valid_rows][barrier_valid]
                delta = raw_gap + scaled_margin
                active = delta > 0
                if not active.any():
                    continue
                weights = _rank_weight_from_gap(raw_gap[active], args, score_scale)
                margin_loss = _weighted_smooth_rank_margin(delta[active], scaled_tau, weights)
            else:
                map_key, label_key = scope_to_map[scope]
                class_to_level = hierarchy_maps[map_key].to(image_z.device)
                related_mask = class_to_level.view(1, -1).eq(labels[label_key].view(-1, 1)) & not_self
                unrelated_mask = class_to_level.view(1, -1).ne(labels[label_key].view(-1, 1)) & not_self
                valid_rows = related_mask.any(dim=1) & unrelated_mask.any(dim=1)
                if not valid_rows.any():
                    continue

                k = min(topk, scores.size(1))
                related_values = scaled_scores.masked_fill(~related_mask, float("-inf"))[valid_rows].topk(k, dim=1).values
                unrelated_values = scaled_scores.masked_fill(~unrelated_mask, float("-inf"))[valid_rows].topk(k, dim=1).values
                related_finite = torch.isfinite(related_values)
                unrelated_finite = torch.isfinite(unrelated_values)
                related_barrier, related_valid = _last_finite_topk(related_values, related_finite)
                unrelated_barrier, unrelated_valid = _last_finite_topk(unrelated_values, unrelated_finite)
                valid_pairs = related_valid & unrelated_valid
                if not valid_pairs.any():
                    continue
                # Coverage not domination: require several related candidates to
                # approach the unrelated Top-K boundary, with a weaker margin.
                # The MSI late-hier objective uses this on fused/prototype logits,
                # so it changes the candidate list without forcing a new Top-1.
                delta = unrelated_barrier[valid_pairs] + 0.5 * scaled_margin - related_barrier[valid_pairs]
                active = delta > 0
                if not active.any():
                    continue
                margin_loss = _smooth_rank_margin(delta[active], scaled_tau)

            weight_tensor = image_z.new_tensor(float(scope_weight))
            losses.append(weight_tensor * margin_loss)
            weighted_count = weighted_count + weight_tensor

        if not losses:
            return image_z.new_tensor(0.0)
        hier_loss = sum(losses) / weighted_count.clamp_min(1e-6)
        if objective in {"msi_listwise_hier_guard", "sar_listwise_topk_guard"}:
            listwise_scopes = scopes
            if objective == "sar_listwise_topk_guard":
                listwise_scopes = [("topk", 1.0), ("family", 0.12), ("level0", 0.08)]
            listwise = _listwise_hierarchy_coverage_loss(
                scores=scores,
                labels=labels,
                hierarchy_maps=hierarchy_maps,
                score_scale=score_scale,
                temperature=float(getattr(args, "rank_listwise_temperature", 0.08)),
                scopes=listwise_scopes,
            )
            listwise_weight = float(getattr(args, "rank_listwise_weight", 0.35))
            hier_loss = (hier_loss + image_z.new_tensor(listwise_weight) * listwise) / (1.0 + listwise_weight)
        if objective not in {"msi_late_top1_hier_guard", "msi_spectral_top1_hier_guard", "msi_listwise_hier_guard", "sar_listwise_topk_guard"}:
            return hier_loss
        top1_weight = float(getattr(args, "rank_top1_guard_weight", 0.12))
        if top1_weight <= 0:
            return hier_loss
        masked_scores = scaled_scores.masked_fill(~not_self, float("-inf"))
        hardest = masked_scores.max(dim=1).values
        valid_hard = torch.isfinite(hardest)
        if not valid_hard.any():
            return hier_loss
        top1_delta = hardest[valid_hard] + float(getattr(args, "rank_top1_guard_margin", 0.004)) * score_scale - scaled_pos_scores[valid_hard]
        active = top1_delta > 0
        if not active.any():
            return hier_loss
        top1_loss = _smooth_rank_margin(top1_delta[active], scaled_tau)
        return (hier_loss + image_z.new_tensor(top1_weight) * top1_loss) / (1.0 + top1_weight)

    for scope, scope_weight in scopes:
        if scope in {"global", "topk"}:
            mask = not_self
            valid_rows = mask.any(dim=1)
            if not valid_rows.any():
                continue
            masked_scores = scores.masked_fill(~mask, float("-inf"))
            hard_values = masked_scores[valid_rows].topk(min(topk, scores.size(1)), dim=1).values
            finite = torch.isfinite(hard_values)
            if objective == "top1_sharpen" and scope == "global":
                hard_scores = _finite_mean(hard_values, finite)
                margin_loss = F.relu(current_margin + hard_scores - pos_scores[valid_rows]).mean()
            else:
                topk_barrier, barrier_valid = _last_finite_topk(hard_values, finite)
                if not barrier_valid.any():
                    continue
                margin_loss = _smooth_rank_margin(
                    topk_barrier[barrier_valid] + current_margin - pos_scores[valid_rows][barrier_valid],
                    tau,
                )
        else:
            # Coverage objective: related candidates should have a path into
            # Top-K without competing directly with the true species.
            map_key, label_key = scope_to_map[scope]
            class_to_level = hierarchy_maps[map_key].to(image_z.device)
            related_mask = class_to_level.view(1, -1).eq(labels[label_key].view(-1, 1)) & not_self
            unrelated_mask = class_to_level.view(1, -1).ne(labels[label_key].view(-1, 1)) & not_self
            valid_rows = related_mask.any(dim=1) & unrelated_mask.any(dim=1)
            if not valid_rows.any():
                continue

            k = min(topk, scores.size(1))
            related_values = scores.masked_fill(~related_mask, float("-inf"))[valid_rows].topk(k, dim=1).values
            unrelated_values = scores.masked_fill(~unrelated_mask, float("-inf"))[valid_rows].topk(k, dim=1).values
            related_finite = torch.isfinite(related_values)
            unrelated_finite = torch.isfinite(unrelated_values)
            if objective == "top1_sharpen":
                related_scores = _finite_mean(related_values, related_finite)
                unrelated_scores = _finite_mean(unrelated_values, unrelated_finite)
                margin_loss = F.relu(current_margin + unrelated_scores - related_scores).mean()
            else:
                related_best = related_values[:, 0]
                unrelated_barrier, barrier_valid = _last_finite_topk(unrelated_values, unrelated_finite)
                valid_pairs = torch.isfinite(related_best) & barrier_valid
                if not valid_pairs.any():
                    continue
                margin_loss = _smooth_rank_margin(
                    unrelated_barrier[valid_pairs] + current_margin - related_best[valid_pairs],
                    tau,
                )

        weight_tensor = image_z.new_tensor(float(scope_weight))
        losses.append(weight_tensor * margin_loss)
        weighted_count = weighted_count + weight_tensor

    if not losses:
        return image_z.new_tensor(0.0)
    return sum(losses) / weighted_count.clamp_min(1e-6)


def configure_image_trainable(args: argparse.Namespace, image_encoder: torch.nn.Module) -> None:
    if args.modality == "sar":
        mode = args.sar_tune_mode
        if mode == "full":
            for p in image_encoder.parameters():
                p.requires_grad_(True)
        elif mode == "full_last":
            for p in image_encoder.parameters():
                p.requires_grad_(False)
            features = getattr(image_encoder, "features", None)
            if features is not None:
                for block in features[-3:]:
                    for p in block.parameters():
                        p.requires_grad_(True)
            for name, param in image_encoder.named_parameters():
                if name.startswith(("hierarchy_heads", "geo_mlp", "effnet_feature_proj", "effnet_token_proj")):
                    param.requires_grad_(True)
        elif mode == "tail":
            for p in image_encoder.parameters():
                p.requires_grad_(False)
            for name, param in image_encoder.named_parameters():
                if name.startswith(("features.6", "features.7", "hierarchy_heads", "geo_mlp", "effnet_feature_proj", "effnet_token_proj")):
                    param.requires_grad_(True)
        elif mode == "head":
            for p in image_encoder.parameters():
                p.requires_grad_(False)
            for name, param in image_encoder.named_parameters():
                if name.startswith(("hierarchy_heads", "geo_mlp", "effnet_feature_proj", "effnet_token_proj")):
                    param.requires_grad_(True)
        else:
            raise ValueError(f"Unsupported sar_tune_mode={mode}")


def build_image_encoder(args: argparse.Namespace, num_classes: Mapping[str, int]) -> Tuple[torch.nn.Module, int]:
    if args.modality == "optical":
        if args.optical_backbone == "convnext_nir":
            model = ForestOpticalConvNeXtNIR(
                variant=args.convnext_variant,
                checkpoint_path=args.convnext_checkpoint,
                input_size=args.input_size,
                feature_dim=args.optical_feature_dim,
                num_level0=num_classes["level0"],
                num_family=num_classes["family"],
                num_genus=num_classes["genus"],
                num_species=num_classes["species"],
                dropout=args.dropout,
                train_mode=args.convnext_train_mode,
                use_nir=not args.no_nir,
                spectral_alpha_init=args.spectral_alpha_init,
                spectral_alpha_max=args.spectral_alpha_max,
                spectral_hidden_dim=args.spectral_hidden_dim,
                nir_dropout_prob=args.nir_dropout_prob,
                use_encoder_geo=args.use_encoder_geo,
            )
            return model, args.optical_feature_dim
        if args.optical_backbone == "dinov3_nir":
            model = ForestOpticalDINOv3NIR(
                model_name=args.dinov3_model_name,
                checkpoint_path=args.dinov3_checkpoint,
                input_size=args.input_size,
                feature_dim=args.optical_feature_dim,
                num_level0=num_classes["level0"],
                num_family=num_classes["family"],
                num_genus=num_classes["genus"],
                num_species=num_classes["species"],
                dropout=args.dropout,
                train_mode=args.dinov3_train_mode,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                unfreeze_blocks=args.optical_unfreeze_blocks,
                use_nir=not args.no_nir,
                spectral_alpha_init=args.spectral_alpha_init,
                spectral_alpha_max=args.spectral_alpha_max,
                spectral_hidden_dim=args.spectral_hidden_dim,
                nir_dropout_prob=args.nir_dropout_prob,
                nir_fusion_mode=args.nir_fusion_mode,
                use_nir_indices=args.use_nir_indices,
                use_center_pool=args.use_optical_center_pool,
                center_pool_strength=args.optical_center_pool_strength,
                center_pool_residual_scale=args.optical_center_pool_residual_scale,
                use_encoder_geo=args.use_encoder_geo,
                require_pretrained=True,
            )
            return model, args.optical_feature_dim
        model = ForestOpticalCLIPAdapter(
            checkpoint_path=args.remoteclip_checkpoint,
            ggt_checkpoint_path="",
            clip_model_name=args.clip_model,
            input_size=args.input_size,
            feature_dim=args.optical_feature_dim,
            num_level0=num_classes["level0"],
            num_family=num_classes["family"],
            num_genus=num_classes["genus"],
            num_species=num_classes["species"],
            dropout=args.dropout,
            use_nir=not args.no_nir,
            use_spectral_aux=not args.no_nir,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            unfreeze_blocks=args.optical_unfreeze_blocks,
            use_center_token_dropout=False,
            spectral_alpha_init=args.spectral_alpha_init,
            spectral_alpha_max=args.spectral_alpha_max,
            spectral_hidden_dim=args.spectral_hidden_dim,
            nir_dropout_prob=args.nir_dropout_prob,
            use_encoder_geo=args.use_encoder_geo,
        )
        return model, args.optical_feature_dim
    if args.modality == "msi":
        model = ForestMSISpectralSetEncoder(
            feature_dim=args.embed_dim,
            pixel_embed_dim=args.msi_pixel_embed_dim,
            use_indices=not args.no_indices,
            use_multiscale_conv=not args.no_multiscale,
            decur_alpha_init=args.decur_alpha_init,
            decur_alpha_max=args.decur_alpha_max,
            perceiver_queries=args.perceiver_queries,
            perceiver_layers=args.perceiver_layers,
            perceiver_heads=args.perceiver_heads,
            band_dropout=args.band_dropout,
            index_dropout=args.index_dropout,
            spectral_noise_std=args.spectral_noise_std,
            geo_augment_prob=0.0,
            dropout=args.dropout,
            num_level0=num_classes["level0"],
            num_family=num_classes["family"],
            num_genus=num_classes["genus"],
            num_species=num_classes["species"],
            checkpoint_path=None,
            clip_model_name=args.clip_model,
            local_files_only=args.local_files_only,
            decur_checkpoint_path=args.decur_checkpoint,
            decur_train_mode=args.decur_train_mode,
            decur_lora_r=args.decur_lora_r,
            decur_lora_alpha=args.decur_lora_alpha,
            decur_lora_dropout=args.decur_lora_dropout,
            decur_lora_scope=args.decur_lora_scope,
            use_decur_aux=not args.no_decur_aux,
            only_decur=args.only_decur,
            use_center_pool=args.use_msi_center_pool,
            center_pool_strength=args.msi_center_pool_strength,
            center_pool_residual_scale=args.msi_center_pool_residual_scale,
            use_center_input_prior=args.use_msi_center_input_prior,
            center_input_strength=args.msi_center_input_strength,
            use_center_token_dropout=args.use_msi_center_token_dropout,
            center_token_dropout=args.msi_center_token_dropout,
            use_encoder_geo=args.use_encoder_geo,
            use_trait_tokens=args.use_msi_trait_tokens,
            use_band_stat_tokens=args.use_msi_band_stat_tokens,
            input_norm=args.msi_input_norm,
            decur_input_norm=args.msi_decur_input_norm,
        )
        return model, args.embed_dim
    model = ForestCLIPSAREncoder(
        feature_dim=args.sar_feature_dim,
        dropout=args.dropout,
        num_level0=num_classes["level0"],
        num_family=num_classes["family"],
        num_genus=num_classes["genus"],
        num_species=num_classes["species"],
        resize_to=args.input_size,
        ggt_checkpoint_path=args.ggt_checkpoint,
        clip_model_name=args.clip_model,
        local_files_only=args.local_files_only,
        use_learned_resize=False,
        use_speckle_norm=not args.no_speckle_norm,
        use_sar_prior=False,
        use_center_spatial_dropout=False,
        resize_mode=args.sar_resize_mode,
        train_rotate90=args.sar_train_rotate90,
        rotate_after_resize=args.sar_rotate_after_resize,
        baseline_feature_projector=args.sar_baseline_feature_projector,
        init_from_effb0_baseline=None if args.no_effb0_baseline_init else args.effb0_sar_checkpoint,
        use_decur_sar=args.use_decur_sar,
        decur_lora_r=args.decur_lora_r,
        decur_train_mode=args.decur_train_mode,
        use_center_pool=args.use_sar_center_pool,
        center_pool_strength=args.sar_center_pool_strength,
        center_pool_residual_scale=args.sar_center_pool_residual_scale,
        use_encoder_geo=args.use_encoder_geo,
    )
    configure_image_trainable(args, model)
    return model, getattr(model, "global_dim", args.sar_feature_dim)


def train_one_epoch(
    model: ForestSingleModalSemCLIP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: MultiPositiveInfoNCELoss,
    mappings: Mapping[str, Mapping[str, int]],
    train_ds: SingleModalSemCLIPDataset,
    text_queries: List[Dict[str, str]],
    hierarchy_maps: Mapping[str, torch.Tensor],
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler],
    args: argparse.Namespace,
    epoch: int,
    teacher: Optional[FrozenGGTMSITeacher] = None,
    teacher_species_prototypes: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_hce = 0.0
    total_clip = 0.0
    total_proto_ce = 0.0
    total_rank = 0.0
    total_rank_eff = 0.0
    total_rgb_anchor = 0.0
    total_teacher_kl = 0.0
    total_teacher_cos = 0.0
    total_msi_late = 0.0
    total_msi_multi_view = 0.0
    total_msi_dual_final = 0.0
    total_msi_dual_fused = 0.0
    total_msi_dual_decur = 0.0
    total_msi_dual_spectral = 0.0
    total_msi_broad = 0.0
    total_msi_broad_top5 = 0.0
    total_msi_broad_hier = 0.0
    total_msi_broad_preserve = 0.0
    total_msi_broad_entropy = 0.0
    total_msi_branch = 0.0
    total_msi_rel_main = 0.0
    total_msi_rel_spectral = 0.0
    total_msi_rel_decur = 0.0
    total_msi_preserve = 0.0
    n = 0
    rank_species_proto: Optional[torch.Tensor] = None
    need_species_proto = (
        (args.prototype_ce_weight > 0 and epoch >= args.prototype_ce_start_epoch)
        or (args.rank_sharp_weight > 0 and epoch >= args.rank_sharp_start_epoch)
        or (args.modality == "msi" and args.msi_broad_loss_weight > 0 and hasattr(model, "compute_sharp_broad_loss"))
        or (args.modality == "msi" and args.use_msi_branch_alignment and args.msi_branch_gate_mode == "prototype_confidence")
        or (teacher is not None and args.ggt_teacher_kl_weight > 0 and teacher_species_prototypes is not None)
    )
    if need_species_proto:
        with torch.no_grad():
            rank_species_proto = build_context_prototypes(
                model,
                text_queries,
                train_ds,
                mappings,
                device,
                batch_size=args.prototype_batch_size,
            )["species"].detach()
        model.train()
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(pbar, start=1):
        images = batch["images"].to(device=device, dtype=torch.float32)
        aux = batch["auxiliary_data"].to(device=device, dtype=torch.float32)
        aux_mask = batch["aux_mask"].to(device=device, dtype=torch.bool)
        labels = labels_from_text(batch["text_data"], mappings, device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
            out = model(
                images,
                batch["text_data"],
                aux,
                aux_mask,
                geo=aux if args.use_encoder_geo else None,
                geo_mask=aux_mask if args.use_encoder_geo else None,
                species_prototypes=rank_species_proto if args.msi_branch_gate_mode == "prototype_confidence" else None,
            )
            if hasattr(model, "compute_dual_path_clip_loss"):
                clip_terms = model.compute_dual_path_clip_loss(
                    out,
                    labels["species"],
                    decur_weight=args.msi_dual_decur_loss_weight,
                    spectral_weight=args.msi_dual_spectral_loss_weight,
                    fused_weight=args.msi_dual_fused_loss_weight,
                    multi_positive=not args.no_multi_positive,
                )
                clip_loss = clip_terms["total"]
                out["msi_dual_clip_final"] = clip_terms["final"]
                out["msi_dual_clip_fused"] = clip_terms["fused"]
                out["msi_dual_clip_decur"] = clip_terms["decur"]
                out["msi_dual_clip_spectral"] = clip_terms["spectral"]
            else:
                clip_loss = loss_fn(
                    out["image_feature"].float(),
                    out["context_feature"].float(),
                    out["logit_scale"].float(),
                    labels["species"],
                )
            hce_loss = compute_hce_loss(out["logits"], labels, args.label_smoothing)
            rank_score_override = None
            if (
                rank_species_proto is not None
                and args.modality == "msi"
                and (
                    args.msi_rank_target == "retrieval"
                    or str(args.rank_objective).lower() in {
                        "msi_late_topk",
                        "msi_late_top1_topk_guard",
                        "msi_late_top1_hier_guard",
                    }
                )
            ):
                rank_score_override = model.retrieval_logits(out["image_feature"].float(), out, rank_species_proto)
            if (
                rank_species_proto is not None
                and args.modality == "msi"
                and args.msi_rank_target in {"main", "spectral", "decur", "final"}
            ):
                rank_feature_key = {
                    "main": "msi_main_image_feature",
                    "spectral": "spectral_image_feature",
                    "decur": "decur_image_feature",
                    "final": "image_feature",
                }[args.msi_rank_target]
                if isinstance(out.get(rank_feature_key), torch.Tensor):
                    rank_score_override = F.normalize(out[rank_feature_key].float(), dim=-1) @ F.normalize(
                        rank_species_proto.to(device=out[rank_feature_key].device, dtype=out[rank_feature_key].dtype),
                        dim=-1,
                    ).t()
            rank_loss = out["image_feature"].new_tensor(0.0) if (rank_species_proto is None) else taxonomy_aware_rank_sharp_loss(
                image_z=out["image_feature"].float(),
                species_prototypes=rank_species_proto,
                labels=labels,
                hierarchy_maps=hierarchy_maps,
                args=args,
                epoch=epoch,
                score_override=rank_score_override,
            )
            rank_loss_eff = _apply_aux_loss_transform(
                rank_loss,
                args.rank_loss_transform,
                args.rank_loss_transform_tau,
            )
            prototype_ce_loss = out["image_feature"].new_tensor(0.0)
            if (
                args.prototype_ce_weight > 0
                and epoch >= args.prototype_ce_start_epoch
                and rank_species_proto is not None
                and rank_species_proto.numel() > 0
            ):
                proto_scores = model.retrieval_logits(
                    out["image_feature"].float(),
                    out,
                    rank_species_proto,
                )
                proto_logits = out["logit_scale"].float().clamp(1.0, 100.0) * proto_scores.float()
                prototype_ce_loss = F.cross_entropy(
                    proto_logits,
                    labels["species"],
                    label_smoothing=min(float(args.label_smoothing), 0.03),
                )
            rgb_anchor_loss = out["image_feature"].new_tensor(0.0)
            if args.rgb_anchor_weight > 0 and isinstance(out.get("rgb_anchor_loss"), torch.Tensor):
                rgb_anchor_loss = torch.nan_to_num(out["rgb_anchor_loss"], nan=0.0, posinf=1.0, neginf=0.0)
            msi_branch_loss = out["image_feature"].new_tensor(0.0)
            if args.use_msi_branch_alignment:
                branch_terms = []
                if args.msi_branch_spectral_weight > 0 and isinstance(out.get("spectral_image_feature"), torch.Tensor):
                    branch_terms.append(args.msi_branch_spectral_weight * loss_fn(
                        out["spectral_image_feature"].float(),
                        out["context_feature"].float(),
                        out["logit_scale"].float(),
                        labels["species"],
                    ))
                if args.msi_branch_decur_weight > 0 and isinstance(out.get("decur_image_feature"), torch.Tensor):
                    branch_terms.append(args.msi_branch_decur_weight * loss_fn(
                        out["decur_image_feature"].float(),
                        out["context_feature"].float(),
                        out["logit_scale"].float(),
                        labels["species"],
                    ))
                if branch_terms:
                    msi_branch_loss = sum(branch_terms)
                if args.msi_branch_preserve_weight > 0 and isinstance(out.get("msi_branch_preserve_loss"), torch.Tensor):
                    preserve = _apply_aux_loss_transform(
                        out["msi_branch_preserve_loss"],
                        args.msi_preserve_loss_transform,
                        args.msi_preserve_loss_transform_tau,
                    )
                    msi_branch_loss = msi_branch_loss + args.msi_branch_preserve_weight * preserve
            msi_late_loss = out["image_feature"].new_tensor(0.0)
            if args.use_msi_semantic_late_interaction and args.msi_late_interaction_loss_weight > 0:
                if isinstance(out.get("msi_late_logits"), torch.Tensor):
                    pos = labels["species"].view(-1, 1).eq(labels["species"].view(1, -1)).to(out["msi_late_logits"].dtype)
                    msi_late_loss = MultiPositiveInfoNCELoss._multi_positive_ce(out["msi_late_logits"].float(), pos)
            msi_multi_view_loss = out["image_feature"].new_tensor(0.0)
            if args.msi_multi_view_loss_weight > 0 and isinstance(out.get("msi_multi_view_logits"), torch.Tensor):
                pos = labels["species"].view(-1, 1).eq(labels["species"].view(1, -1)).to(out["msi_multi_view_logits"].dtype)
                msi_multi_view_loss = MultiPositiveInfoNCELoss._multi_positive_ce(out["msi_multi_view_logits"].float(), pos)
            teacher_kl_loss = out["image_feature"].new_tensor(0.0)
            teacher_cos_loss = out["image_feature"].new_tensor(0.0)
            if teacher is not None and (args.ggt_teacher_kl_weight > 0 or args.ggt_teacher_feature_weight > 0):
                with torch.no_grad():
                    teacher_out = teacher(images, batch["text_data"], aux, aux_mask)
                if teacher_species_prototypes is not None and teacher_species_prototypes.numel() > 0:
                    with torch.no_grad():
                        teacher_logits = (
                            teacher_out["image_feature"].float()
                            @ teacher_species_prototypes.to(device=out["image_feature"].device, dtype=out["image_feature"].dtype).t()
                        ) / max(args.ggt_teacher_temperature, 1e-6)
                    student_logits = (
                        out["image_feature"].float()
                        @ rank_species_proto.to(device=out["image_feature"].device, dtype=out["image_feature"].dtype).t()
                    ) / max(args.ggt_teacher_temperature, 1e-6) if rank_species_proto is not None else (
                        out["image_feature"].float() @ out["context_feature"].float().t()
                    ) / max(args.ggt_teacher_temperature, 1e-6)
                else:
                    student_logits = out["image_feature"].float() @ out["context_feature"].float().t() / max(args.ggt_teacher_temperature, 1e-6)
                    teacher_logits = teacher_out["logits"].float() * (0.07 / max(args.ggt_teacher_temperature, 1e-6))
                teacher_kl_loss = F.kl_div(
                    F.log_softmax(student_logits, dim=1),
                    F.softmax(teacher_logits.detach(), dim=1),
                    reduction="batchmean",
                )
                teacher_cos_loss = (1.0 - F.cosine_similarity(
                    out["image_feature"].float(),
                    teacher_out["image_feature"].float().detach(),
                    dim=-1,
                )).mean()
            msi_broad_loss = out["image_feature"].new_tensor(0.0)
            msi_broad_terms = {
                "top5": msi_broad_loss,
                "hier": msi_broad_loss,
                "preserve": msi_broad_loss,
                "entropy": msi_broad_loss,
            }
            if (
                args.modality == "msi"
                and hasattr(model, "compute_sharp_broad_loss")
                and rank_species_proto is not None
                and args.msi_broad_loss_weight > 0
            ):
                msi_broad_terms = model.compute_sharp_broad_loss(
                    out,
                    labels,
                    rank_species_proto,
                    hierarchy_maps,
                    top5_weight=args.msi_broad_top5_weight,
                    hier_weight=args.msi_broad_hier_weight,
                    preserve_weight=args.msi_broad_preserve_weight,
                    entropy_weight=args.msi_broad_entropy_weight,
                    temperature=args.msi_broad_loss_temperature,
                )
                msi_broad_loss = msi_broad_terms["total"]
            loss = (
                args.w_hce * hce_loss
                + args.clip_weight * clip_loss
                + args.prototype_ce_weight * prototype_ce_loss
                + args.rank_sharp_weight * rank_loss_eff
                + args.rgb_anchor_weight * rgb_anchor_loss
                + msi_branch_loss
                + args.msi_late_interaction_loss_weight * msi_late_loss
                + args.msi_multi_view_loss_weight * msi_multi_view_loss
                + args.ggt_teacher_kl_weight * teacher_kl_loss
                + args.ggt_teacher_feature_weight * teacher_cos_loss
                + args.msi_broad_loss_weight * msi_broad_loss
            )
            loss = loss / args.grad_accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if step % args.grad_accum_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        raw_loss = float(loss.detach().cpu()) * args.grad_accum_steps
        raw_hce = float(hce_loss.detach().cpu())
        raw_clip = float(clip_loss.detach().cpu())
        raw_proto_ce = float(prototype_ce_loss.detach().cpu())
        raw_rank = float(rank_loss.detach().cpu())
        raw_rank_eff = float(rank_loss_eff.detach().cpu())
        raw_msi_branch = float(msi_branch_loss.detach().cpu())
        raw_msi_preserve = float(out.get("msi_branch_preserve_loss", out["image_feature"].new_tensor(0.0)).detach().cpu())
        raw_teacher_kl = float(teacher_kl_loss.detach().cpu())
        raw_teacher_cos = float(teacher_cos_loss.detach().cpu())
        raw_msi_late = float(msi_late_loss.detach().cpu())
        raw_msi_multi_view = float(msi_multi_view_loss.detach().cpu())
        raw_msi_dual_final = float(out.get("msi_dual_clip_final", out["image_feature"].new_tensor(0.0)).detach().cpu())
        raw_msi_dual_fused = float(out.get("msi_dual_clip_fused", out["image_feature"].new_tensor(0.0)).detach().cpu())
        raw_msi_dual_decur = float(out.get("msi_dual_clip_decur", out["image_feature"].new_tensor(0.0)).detach().cpu())
        raw_msi_dual_spectral = float(out.get("msi_dual_clip_spectral", out["image_feature"].new_tensor(0.0)).detach().cpu())
        raw_msi_broad = float(msi_broad_loss.detach().cpu())
        raw_msi_broad_top5 = float(msi_broad_terms["top5"].detach().cpu())
        raw_msi_broad_hier = float(msi_broad_terms["hier"].detach().cpu())
        raw_msi_broad_preserve = float(msi_broad_terms["preserve"].detach().cpu())
        raw_msi_broad_entropy = float(msi_broad_terms["entropy"].detach().cpu())
        total_loss += raw_loss
        total_hce += raw_hce
        total_clip += raw_clip
        total_proto_ce += raw_proto_ce
        total_rank += raw_rank
        total_rank_eff += raw_rank_eff
        total_msi_branch += raw_msi_branch
        total_msi_preserve += raw_msi_preserve
        total_msi_late += raw_msi_late
        total_msi_multi_view += raw_msi_multi_view
        total_msi_dual_final += raw_msi_dual_final
        total_msi_dual_fused += raw_msi_dual_fused
        total_msi_dual_decur += raw_msi_dual_decur
        total_msi_dual_spectral += raw_msi_dual_spectral
        total_msi_broad += raw_msi_broad
        total_msi_broad_top5 += raw_msi_broad_top5
        total_msi_broad_hier += raw_msi_broad_hier
        total_msi_broad_preserve += raw_msi_broad_preserve
        total_msi_broad_entropy += raw_msi_broad_entropy
        total_teacher_kl += raw_teacher_kl
        total_teacher_cos += raw_teacher_cos
        raw_rgb_anchor = float(rgb_anchor_loss.detach().cpu())
        total_rgb_anchor += raw_rgb_anchor
        rel = out.get("msi_branch_reliability")
        if isinstance(rel, torch.Tensor) and rel.ndim == 2 and rel.size(1) >= 3:
            rel_mean = rel.detach().float().mean(dim=0).cpu()
            total_msi_rel_main += float(rel_mean[0])
            total_msi_rel_spectral += float(rel_mean[1])
            total_msi_rel_decur += float(rel_mean[2])
        n += 1
        pbar.set_postfix({
            "loss": f"{raw_loss:.4f}",
            "hce": f"{raw_hce:.4f}",
            "clip": f"{raw_clip:.4f}",
            "pce": f"{raw_proto_ce:.4f}",
            "rank": f"{raw_rank:.4f}",
            "b_clip": f"{raw_msi_branch:.4f}",
            "b_keep": f"{raw_msi_preserve:.4f}",
            "late": f"{raw_msi_late:.4f}",
            "mv": f"{raw_msi_multi_view:.4f}",
            "dual_f": f"{raw_msi_dual_fused:.4f}",
            "dual_d": f"{raw_msi_dual_decur:.4f}",
            "dual_s": f"{raw_msi_dual_spectral:.4f}",
            "broad": f"{raw_msi_broad:.4f}",
            "b_top5": f"{raw_msi_broad_top5:.4f}",
            "t_kl": f"{raw_teacher_kl:.4f}",
            "t_cos": f"{raw_teacher_cos:.4f}",
            "rgb_anchor": f"{raw_rgb_anchor:.4f}",
            "scale": f"{float(out['logit_scale'].detach().cpu()):.2f}",
        })
    return {
        "loss": total_loss / max(1, n),
        "hce_loss": total_hce / max(1, n),
        "clip_loss": total_clip / max(1, n),
        "prototype_ce_loss": total_proto_ce / max(1, n),
        "rank_sharp_loss": total_rank / max(1, n),
        "rank_sharp_loss_eff": total_rank_eff / max(1, n),
        "rgb_anchor_loss": total_rgb_anchor / max(1, n),
        "msi_branch_clip_loss": total_msi_branch / max(1, n),
        "msi_branch_preserve_loss": total_msi_preserve / max(1, n),
        "msi_late_interaction_loss": total_msi_late / max(1, n),
        "msi_multi_view_loss": total_msi_multi_view / max(1, n),
        "msi_dual_clip_final": total_msi_dual_final / max(1, n),
        "msi_dual_clip_fused": total_msi_dual_fused / max(1, n),
        "msi_dual_clip_decur": total_msi_dual_decur / max(1, n),
        "msi_dual_clip_spectral": total_msi_dual_spectral / max(1, n),
        "msi_broad_loss": total_msi_broad / max(1, n),
        "msi_broad_top5_loss": total_msi_broad_top5 / max(1, n),
        "msi_broad_hier_loss": total_msi_broad_hier / max(1, n),
        "msi_broad_preserve_loss": total_msi_broad_preserve / max(1, n),
        "msi_broad_entropy_loss": total_msi_broad_entropy / max(1, n),
        "msi_rel_main": total_msi_rel_main / max(1, n),
        "msi_rel_spectral": total_msi_rel_spectral / max(1, n),
        "msi_rel_decur": total_msi_rel_decur / max(1, n),
        "ggt_teacher_kl_loss": total_teacher_kl / max(1, n),
        "ggt_teacher_feature_loss": total_teacher_cos / max(1, n),
    }


def selection_metric_from_levels(
    levels: Mapping[str, Mapping[str, float]],
    selection_topk: str,
    top5_weight: float,
) -> float:
    species = levels.get("species", {})
    if selection_topk == "composite":
        return float(species.get("top1", 0.0)) + float(top5_weight) * float(species.get("top5", 0.0))
    return float(species.get(selection_topk, 0.0))


def make_run_dirs(args: argparse.Namespace) -> Tuple[str, str, str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    tag = args.exp_tag or (
        f"{args.modality}_semclip_infonce_text{args.tune_text}_geo{args.tune_geo}_"
        f"bs{args.batch_size}_seed{args.seed}"
    )
    run_name = f"{timestamp}_{tag}"
    ckpt_dir = os.path.join(args.ckpt_root, args.modality, run_name)
    exp_dir = os.path.join(args.exp_root, args.modality, run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(exp_dir, exist_ok=True)
    return run_name, ckpt_dir, exp_dir


def write_summary(path: str, metrics: Mapping[str, object]) -> None:
    val_ret = metrics.get("val_metrics", {}).get("retrieval", {})
    test_ret = metrics.get("test_metrics", {}).get("retrieval", {})
    val_cal = metrics.get("val_metrics", {}).get("calibrated", {})
    test_cal = metrics.get("test_metrics", {}).get("calibrated", {})
    lines = [
        f"# Single-modal SemCLIP: {metrics.get('modality')}",
        "",
        f"- run: `{metrics.get('run_name')}`",
        f"- best_epoch: `{metrics.get('best_epoch')}`",
        f"- best_val_selection_metric: `{metrics.get('best_val_selection_metric', metrics.get('best_val_species_top1'))}`",
        f"- best_val_species_top1: `{metrics.get('best_val_species_top1')}`",
        "- main_metric: `retrieval.levels.species.top1`",
        f"- loss: `{metrics.get('config', {}).get('w_hce')} * HCE + "
        f"{metrics.get('config', {}).get('prototype_ce_weight', 0.0)} * frozen_text_prototype_CE + "
        f"{metrics.get('config', {}).get('clip_weight')} * bidirectional multi-positive InfoNCE + "
        f"{metrics.get('config', {}).get('rank_sharp_weight')} * taxonomy_rank_{metrics.get('config', {}).get('rank_objective')} + "
        f"{metrics.get('config', {}).get('msi_branch_spectral_weight', 0.0)} * MSI_spectral_branch_InfoNCE + "
        f"{metrics.get('config', {}).get('msi_branch_decur_weight', 0.0)} * MSI_DeCUR_branch_InfoNCE + "
        f"{metrics.get('config', {}).get('msi_multi_view_loss_weight', 0.0)} * MSI_multiview_batch_CE + "
        f"{metrics.get('config', {}).get('ggt_teacher_kl_weight', 0.0)} * GGT_guided_retrieval_KL + "
        f"{metrics.get('config', {}).get('ggt_teacher_feature_weight', 0.0)} * GGT_guided_embedding_cos + "
        f"{metrics.get('config', {}).get('msi_broad_loss_weight', 0.0)} * MSI_broad_loss`",
        f"- selection_source: `{metrics.get('config', {}).get('selection_source')}`",
        f"- prompt_style: `{metrics.get('config', {}).get('prompt_style')}`",
        f"- text_tune: `{metrics.get('config', {}).get('tune_text')}`  geo_tune: `{metrics.get('config', {}).get('tune_geo')}`",
        f"- ggt_guided_semantic_alignment: `{metrics.get('ggt_guided_semantic_alignment', metrics.get('ggt_teacher_distillation', {})).get('enabled', False)}`",
        "- ggt_guidance_scope: `training-only MSI semantic geometry regularization; final inference and fusion use the self MSI encoder only`",
        "- hierarchy_metric_policy: `levels are derived from species retrieval via species_to_genus/family/level0; independent level prototype retrieval is diagnostic only`",
        "",
        "## Val Retrieval Metrics",
        "",
        "| Level | Top-1 | Top-5 | Total |",
        "|---|---:|---:|---:|",
    ]
    val_levels = val_ret.get("levels", {}) if isinstance(val_ret, Mapping) else {}
    for level in MODEL_LEVELS:
        m = val_levels.get(level, {})
        lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")
    lines += [
        "",
        "## Test Retrieval Metrics",
        "",
        "| Level | Top-1 | Top-5 | Total |",
        "|---|---:|---:|---:|",
    ]
    test_levels = test_ret.get("levels", {}) if isinstance(test_ret, Mapping) else {}
    for level in MODEL_LEVELS:
        m = test_levels.get(level, {})
        lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")
    for subset in ("val", "test"):
        retrieval = metrics.get(f"{subset}_metrics", {}).get("retrieval", {})
        ch = retrieval.get("candidate_hierarchy", {}) if isinstance(retrieval, Mapping) else {}
        lines += [
            "",
            f"## {subset.title()} Retrieval Candidate Hierarchy",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
        for key in [
            "species_top1",
            "species_top5",
            "wrong_species_total",
            "wrong_same_genus",
            "wrong_same_family",
            "wrong_same_level0",
            "top5_contains_same_genus",
            "top5_contains_same_family",
            "top5_contains_same_level0",
        ]:
            lines.append(f"| {key} | {ch.get(key, 0)} |")
    for subset in ("val", "test"):
        calibrated = metrics.get(f"{subset}_metrics", {}).get("calibrated", {})
        levels = calibrated.get("levels", {}) if isinstance(calibrated, Mapping) else {}
        lines += [
            "",
            f"## {subset.title()} Calibrated Diagnostic",
            "",
            "| Level | Top-1 | Top-5 | Total |",
            "|---|---:|---:|---:|",
        ]
        for level in MODEL_LEVELS:
            m = levels.get(level, {})
            lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")
    for subset in ("val", "test"):
        retrieval = metrics.get(f"{subset}_metrics", {}).get("retrieval", {})
        independent = retrieval.get("independent_level_retrieval", {}) if isinstance(retrieval, Mapping) else {}
        if independent:
            lines += [
                "",
                f"## {subset.title()} Independent Level Prototype Retrieval Diagnostic",
                "",
                "| Level | Top-1 | Top-5 | Total |",
                "|---|---:|---:|---:|",
            ]
            for level in MODEL_LEVELS:
                m = independent.get(level, {})
                lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")
    extra_tests = metrics.get("extra_test_metrics", {})
    if isinstance(extra_tests, Mapping):
        for name, extra in extra_tests.items():
            if not isinstance(extra, Mapping):
                continue
            retrieval = extra.get("retrieval", {})
            levels = retrieval.get("levels", {}) if isinstance(retrieval, Mapping) else {}
            lines += [
                "",
                f"## Extra Test Retrieval: {name}",
                "",
                "| Level | Top-1 | Top-5 | Total |",
                "|---|---:|---:|---:|",
            ]
            for level in MODEL_LEVELS:
                m = levels.get(level, {})
                lines.append(f"| {level} | {m.get('top1', 0):.2f}% | {m.get('top5', 0):.2f}% | {m.get('total', 0)} |")
            ch = retrieval.get("candidate_hierarchy", {}) if isinstance(retrieval, Mapping) else {}
            lines += [
                "",
                f"## Extra Test Candidate Hierarchy: {name}",
                "",
                "| Metric | Value |",
                "|---|---:|",
            ]
            for key in [
                "species_top1",
                "species_top5",
                "wrong_species_total",
                "wrong_same_genus",
                "wrong_same_family",
                "wrong_same_level0",
                "top5_contains_same_genus",
                "top5_contains_same_family",
                "top5_contains_same_level0",
            ]:
                lines.append(f"| {key} | {ch.get(key, 0)} |")
    lines += [
        "",
        "## Parameter Breakdown",
        "",
        "| Module | Total | Trainable | Trainable Ratio |",
        "|---|---:|---:|---:|",
    ]
    for key, value in metrics.get("parameter_breakdown", {}).items():
        if not isinstance(value, Mapping) or "total" not in value:
            continue
        if not isinstance(value.get("total", 0), (int, float)):
            continue
        lines.append(
            f"| {key} | {int(value.get('total', 0)):,} | "
            f"{int(value.get('trainable', 0)):,} | {float(value.get('trainable_ratio', 0.0)):.2f}% |"
        )
    lines += ["", "## Training Config", ""]
    for key, value in metrics.get("config", {}).items():
        lines.append(f"- `{key}`: `{value}`")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def train(args: argparse.Namespace) -> None:
    args = apply_rank_profile(args)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.modality == "optical" and args.optical_backbone == "dinov3_nir" and args.nir_fusion_mode == "spectral_residual":
        if abs(float(args.spectral_alpha_init) - 0.10) < 1e-8:
            args.spectral_alpha_init = 0.03
        if abs(float(args.spectral_alpha_max) - 0.60) < 1e-8:
            args.spectral_alpha_max = 0.15
        if abs(float(args.rgb_anchor_weight)) < 1e-12:
            args.rgb_anchor_weight = 0.05
        args.use_nir_indices = False if getattr(args, "disable_nir_indices", False) else True
    if args.modality == "msi" and args.no_decur_aux:
        args.msi_semantic_decur_residual_init = 0.0
        args.msi_semantic_decur_residual_max = 0.0
        args.msi_multi_view_decur_weight = 0.0
        args.msi_broad_decur_weight = 0.0
        args.msi_branch_max_decur_weight = 0.0
    run_name, ckpt_dir, exp_dir = make_run_dirs(args)

    image_dir = os.path.join(args.image_root, SingleModalSemCLIPDataset.MODALITY_DIRS[args.modality])
    index = build_image_index(image_dir)
    species_profiles = load_species_profiles(args.species_profile_path)
    train_ds = SingleModalSemCLIPDataset(
        args.modality, args.train_csv, args.image_root, args.label_root,
        args.max_train_samples, args.input_size, training=True, image_index=index,
        species_profiles=species_profiles,
    )
    val_ds = SingleModalSemCLIPDataset(
        args.modality, args.val_csv, args.image_root, args.label_root,
        args.max_val_samples, args.input_size, training=False, image_index=index,
        species_profiles=species_profiles,
    )
    test_ds = SingleModalSemCLIPDataset(
        args.modality, args.test_csv, args.image_root, args.label_root,
        args.max_test_samples, args.input_size, training=False, image_index=index,
        species_profiles=species_profiles,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    text_queries = build_text_queries(train_ds)
    mappings = build_label_mappings(text_queries)
    num_classes = {level: max(len(mappings[level]), 1) for level in MODEL_LEVELS}
    hierarchy_maps = build_species_hierarchy_maps(text_queries, mappings)

    image_encoder, image_dim = build_image_encoder(args, num_classes)
    dimension_policy = {
        "visual_feature_dim": int(image_dim),
        "text_feature_dim": int(args.embed_dim),
        "retrieval_dim": int(args.embed_dim),
        "image_to_text_projection": "identity" if int(image_dim) == int(args.embed_dim) else f"{int(image_dim)}->{int(args.embed_dim)}",
        "policy": "Project every modality-specific visual feature to the GGT text embedding dimension before InfoNCE and prototype retrieval.",
    }
    if args.modality == "optical":
        semclip_cls = ForestOpticalSemCLIP
    elif args.modality == "sar":
        semclip_cls = ForestSARSemCLIP
    elif args.msi_semclip_variant == "dual_path_late_fusion":
        semclip_cls = ForestMSIDualPathSemCLIP
        args.use_msi_branch_alignment = True
        args.msi_branch_delta_scale_init = 0.0
        args.msi_branch_delta_scale_max = 0.0
    elif args.msi_semclip_variant == "sharp_broad":
        semclip_cls = ForestMSISharpBroadSemCLIP
        args.use_msi_branch_alignment = True
        args.msi_semantic_fusion_mode = "spectral_feature_anchor_decur_residual"
    else:
        semclip_cls = ForestMSISemCLIP
    model_kwargs = dict(
        image_encoder=image_encoder,
        image_feature_dim=image_dim,
        ggt_checkpoint_path=args.ggt_checkpoint,
        clip_model_name=args.clip_model,
        embed_dim=args.embed_dim,
        local_files_only=args.local_files_only,
        tune_text=args.tune_text,
        tune_geo=args.tune_geo,
        dropout=args.dropout,
        prompt_style=args.prompt_style,
        text_context_mode=args.text_context_mode,
        taxonomy_weight=args.taxonomy_weight,
        description_weight=args.description_weight,
        geo_scale_init=args.geo_scale_init,
        geo_scale_max=args.geo_scale_max,
        use_context_geo=args.use_context_geo,
        context_geo_fusion_mode=args.context_geo_fusion_mode,
        use_text_adapter=args.use_text_adapter,
        text_adapter_checkpoint=args.text_adapter_checkpoint,
        text_adapter_hidden_dim=args.text_adapter_hidden_dim,
        text_adapter_dropout=args.text_adapter_dropout,
        text_adapter_alpha_init=args.text_adapter_alpha_init,
        text_adapter_alpha_max=args.text_adapter_alpha_max,
        text_adapter_trainable=args.text_adapter_trainable,
        use_image_geo_fusion=not args.no_image_geo_fusion,
        image_geo_fusion_mode=args.image_geo_fusion_mode,
        freeze_image_geo_auxiliary=not args.unfreeze_image_geo_auxiliary,
        image_projector_type=args.image_projector_type,
        use_msi_branch_alignment=(args.modality == "msi" and args.use_msi_branch_alignment),
        msi_branch_gate_mode=args.msi_branch_gate_mode,
        msi_branch_feature_dim=args.embed_dim,
        msi_branch_delta_scale_init=args.msi_branch_delta_scale_init,
        msi_branch_delta_scale_max=args.msi_branch_delta_scale_max,
        msi_branch_reliability_temperature=args.msi_branch_reliability_temperature,
        msi_branch_min_main_weight=args.msi_branch_min_main_weight,
        msi_branch_min_spectral_weight=args.msi_branch_min_spectral_weight,
        msi_branch_max_decur_weight=args.msi_branch_max_decur_weight,
        msi_semantic_fusion_mode=args.msi_semantic_fusion_mode,
        msi_semantic_decur_residual_init=args.msi_semantic_decur_residual_init,
        msi_semantic_decur_residual_max=args.msi_semantic_decur_residual_max,
        msi_semantic_spectral_residual_init=args.msi_semantic_spectral_residual_init,
        msi_semantic_spectral_residual_max=args.msi_semantic_spectral_residual_max,
        use_msi_semantic_late_interaction=(args.modality == "msi" and args.use_msi_semantic_late_interaction),
        msi_late_interaction_weight=args.msi_late_interaction_weight,
        msi_late_interaction_loss_weight=args.msi_late_interaction_loss_weight,
        msi_multi_view_retrieval_weight=args.msi_multi_view_retrieval_weight,
        msi_multi_view_loss_weight=args.msi_multi_view_loss_weight,
        msi_multi_view_spectral_weight=args.msi_multi_view_spectral_weight,
        msi_multi_view_decur_weight=args.msi_multi_view_decur_weight,
        num_level0=num_classes["level0"],
        num_family=num_classes["family"],
        num_genus=num_classes["genus"],
        num_species=num_classes["species"],
    )
    if semclip_cls is ForestMSIDualPathSemCLIP:
        model_kwargs.update(
            msi_logit_fusion_mode=args.msi_logit_fusion_mode,
            msi_decur_logit_weight=args.msi_decur_logit_weight,
            msi_spectral_logit_weight=args.msi_spectral_logit_weight,
            msi_main_logit_weight=args.msi_main_logit_weight,
            msi_dual_anchor=args.msi_dual_anchor,
            msi_confidence_gate_scale=args.msi_confidence_gate_scale,
            msi_confidence_gate_bias=args.msi_confidence_gate_bias,
            msi_top1_preserve_bias=args.msi_top1_preserve_bias,
        )
    if semclip_cls is ForestMSISharpBroadSemCLIP:
        model_kwargs.update(
            msi_broad_decur_weight=args.msi_broad_decur_weight,
            msi_broad_spectral_weight=args.msi_broad_spectral_weight,
            msi_broad_late_weight=args.msi_broad_late_weight,
            msi_broad_residual_scale_init=args.msi_broad_residual_scale_init,
            msi_broad_residual_scale_max=args.msi_broad_residual_scale_max,
            msi_broad_top1_bias=args.msi_broad_top1_bias,
            msi_broad_gate_temperature=args.msi_broad_gate_temperature,
        )
    model = semclip_cls(**model_kwargs).to(device)
    model.disable_image_geo_fusion = bool(args.no_image_geo_fusion)
    image_encoder_init_report = load_image_encoder_init(
        model.image_encoder,
        args.image_encoder_init_checkpoint,
    )
    if args.export_only_checkpoint:
        if not args.semantic_feature_export_dir:
            raise ValueError("--semantic_feature_export_dir is required with --export_only_checkpoint")
        checkpoint = torch.load(args.export_only_checkpoint, map_location=device, weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state, strict=True)
        prototypes = build_context_prototypes(
            model, text_queries, train_ds, mappings, device, batch_size=args.prototype_batch_size
        )
        export_dir = Path(args.semantic_feature_export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        for split, dataset in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
            export_no_geo_semantic_features(
                model,
                dataset,
                prototypes,
                device,
                args,
                str(export_dir / f"{split}_semantic.pt"),
                args.export_only_checkpoint,
            )
        print(f"Existing SemAlign checkpoint exported to {export_dir}")
        return
    teacher: Optional[FrozenGGTMSITeacher] = None
    if args.use_ggt_msi_teacher:
        if args.modality != "msi":
            raise ValueError("--use_ggt_msi_teacher is only supported for modality=msi")
        teacher = FrozenGGTMSITeacher(
            ggt_checkpoint_path=args.ggt_checkpoint,
            clip_model_name=args.clip_model,
            teacher_checkpoint_path=args.ggt_msi_teacher_checkpoint,
            local_files_only=args.local_files_only,
            geo_fusion_mode=args.ggt_msi_teacher_geo_fusion_mode,
        ).to(device)
        teacher.eval()
    teacher_species_prototypes: Optional[torch.Tensor] = None
    if teacher is not None:
        teacher_species_prototypes = teacher.build_species_text_prototypes(
            text_queries,
            batch_size=args.prototype_batch_size,
        ).detach()
    loss_fn = MultiPositiveInfoNCELoss(multi_positive=not args.no_multi_positive)
    optimizer = AdamW(
        model.parameter_groups(args.image_lr, args.projector_lr, args.text_lr, args.geo_lr),
        lr=args.projector_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=args.plateau_patience, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.amp))

    print("=" * 80)
    print(f"Single-modal SemCLIP | modality={args.modality} | run={run_name}")
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} classes={num_classes}")
    if args.expected_test_samples is not None and len(test_ds) != args.expected_test_samples:
        raise RuntimeError(
            f"Formal test manifest mismatch: expected {args.expected_test_samples} usable samples, "
            f"got {len(test_ds)} from {args.test_csv}."
        )
    print(f"dimension_policy={dimension_policy}")
    print(
        f"loss={args.w_hce}*HCE + {args.clip_weight}*InfoNCE "
        f"+ {args.prototype_ce_weight}*PrototypeCE "
        f"+ {args.msi_branch_spectral_weight}*MSIBranchSpectral "
        f"+ {args.msi_branch_decur_weight}*MSIBranchDeCUR "
        f"+ {args.ggt_teacher_kl_weight}*GGTGuidedKL "
        f"+ {args.ggt_teacher_feature_weight}*GGTGuidedCos "
        f"multi_positive={not args.no_multi_positive} "
        f"prompt={args.prompt_style} text_context={args.text_context_mode} "
        f"profiles={len(species_profiles)}"
    )
    print(
        f"text_tune={args.tune_text} geo_tune={args.tune_geo} "
        f"encoder_geo={args.use_encoder_geo} image_geo_fusion={not args.no_image_geo_fusion} "
        f"image_geo_mode={args.image_geo_fusion_mode} "
        f"context_geo={args.use_context_geo} context_geo_mode={args.context_geo_fusion_mode}"
    )
    print(f"params={model.parameter_breakdown()['total']}")
    if image_encoder_init_report.get("enabled"):
        print(f"image_encoder_init={image_encoder_init_report}")
    if teacher is not None:
        print(
            "ggt_guided_semantic_alignment=training_only "
            f"checkpoint={args.ggt_msi_teacher_checkpoint} load_report={teacher.load_report}"
        )
    print("=" * 80)

    best_metric = -1.0
    best_epoch = 0
    patience = 0
    history = []
    best_val = None
    for epoch in range(1, args.epochs + 1):
        if epoch <= args.warmup_epochs:
            for group in optimizer.param_groups:
                target_lr = group.setdefault("initial_lr", group["lr"])
                group["lr"] = target_lr * epoch / max(1, args.warmup_epochs)
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            mappings,
            train_ds,
            text_queries,
            hierarchy_maps,
            device,
            scaler,
            args,
            epoch,
            teacher=teacher,
            teacher_species_prototypes=teacher_species_prototypes,
        )
        prototypes = build_context_prototypes(model, text_queries, train_ds, mappings, device, batch_size=args.prototype_batch_size)
        val_metrics = evaluate(model, val_loader, prototypes, mappings, hierarchy_maps, device, args)
        selection_source = args.selection_source
        if selection_source == "auto":
            selection_source = "retrieval" if args.w_hce <= 0 else "calibrated"
        selection_bucket = val_metrics[selection_source]["levels"] if selection_source in {"retrieval", "calibrated"} else val_metrics["levels"]
        val_sp = selection_metric_from_levels(selection_bucket, args.selection_topk, args.selection_top5_weight)
        scheduler.step(val_sp)
        history.append({"epoch": epoch, "train": train_stats, "val": val_metrics})
        print(
            f"[E{epoch:03d}] loss={train_stats['loss']:.4f} "
            f"pce={train_stats.get('prototype_ce_loss', 0.0):.4f} "
            f"rank={train_stats.get('rank_sharp_loss', 0.0):.4f} "
            f"b_clip={train_stats.get('msi_branch_clip_loss', 0.0):.4f} "
            f"late={train_stats.get('msi_late_interaction_loss', 0.0):.4f} "
            f"mv={train_stats.get('msi_multi_view_loss', 0.0):.4f} "
            f"msi_rel={train_stats.get('msi_rel_main', 0.0):.2f}/"
            f"{train_stats.get('msi_rel_spectral', 0.0):.2f}/"
            f"{train_stats.get('msi_rel_decur', 0.0):.2f} "
            f"t_kl={train_stats.get('ggt_teacher_kl_loss', 0.0):.4f} "
            f"t_cos={train_stats.get('ggt_teacher_feature_loss', 0.0):.4f} "
            f"select_{selection_source}_{args.selection_topk}={val_sp:.2f} "
            f"cal_sp={val_metrics['calibrated']['levels']['species']['top1']:.2f} "
            f"ret_sp={val_metrics['retrieval']['levels']['species']['top1']:.2f}"
        )
        if val_sp > best_metric:
            best_metric = val_sp
            best_epoch = epoch
            patience = 0
            best_val = val_metrics
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "mappings": {k: dict(v) for k, v in mappings.items()},
                "text_queries": text_queries,
                "config": serializable_config(args),
            }, os.path.join(ckpt_dir, "best_model.pth"))
        else:
            patience += 1
            if patience >= args.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    best_path = os.path.join(ckpt_dir, "best_model.pth")
    if os.path.exists(best_path):
        state = torch.load(best_path, map_location=device)
        model.load_state_dict(state["model_state_dict"], strict=True)
    prototypes = build_context_prototypes(model, text_queries, train_ds, mappings, device, batch_size=args.prototype_batch_size)
    val_metrics = evaluate(model, val_loader, prototypes, mappings, hierarchy_maps, device, args)
    test_metrics = evaluate(model, test_loader, prototypes, mappings, hierarchy_maps, device, args)

    if args.semantic_feature_export_dir:
        export_dir = Path(args.semantic_feature_export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        for split, dataset in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
            export_no_geo_semantic_features(
                model,
                dataset,
                prototypes,
                device,
                args,
                str(export_dir / f"{split}_semantic.pt"),
                best_path,
            )
    extra_test_metrics = {}
    if args.extra_test_csv:
        extra_name = args.extra_test_name or Path(args.extra_test_csv).stem
        extra_ds = SingleModalSemCLIPDataset(
            args.modality,
            args.extra_test_csv,
            args.image_root,
            args.label_root,
            args.max_extra_test_samples,
            args.input_size,
            training=False,
            image_index=index,
            species_profiles=species_profiles,
        )
        extra_loader = DataLoader(
            extra_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        extra_test_metrics[extra_name] = evaluate(model, extra_loader, prototypes, mappings, hierarchy_maps, device, args)

    metrics = {
        "metrics_schema_version": "forestclip_semclip_v2_species_derived_hierarchy",
        "hierarchy_metric_policy": (
            "formal level0/family/genus/species retrieval metrics are derived from "
            "species prototype retrieval via species_to_genus/family/level0; "
            "independent per-level prototype retrieval is diagnostic only"
        ),
        "run_name": run_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "modality": args.modality,
        "best_epoch": best_epoch,
        "best_val_selection_metric": best_metric,
        "best_val_species_top1": (
            best_val.get("retrieval", {}).get("levels", {}).get("species", {}).get("top1", 0.0)
            if isinstance(best_val, Mapping) else 0.0
        ),
        "data": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds), "num_classes": num_classes},
        "text_context": {
            "species_profile_path": args.species_profile_path,
            "profiles_loaded": len(species_profiles),
            "extra_test_csv": args.extra_test_csv,
            "extra_test_name": args.extra_test_name,
            "text_context_mode": args.text_context_mode,
            "taxonomy_weight": args.taxonomy_weight,
            "description_weight": args.description_weight,
            "use_image_geo_fusion": not args.no_image_geo_fusion,
            "image_geo_fusion_mode": args.image_geo_fusion_mode,
            "image_projector_type": args.image_projector_type,
            "use_context_geo": args.use_context_geo,
            "context_geo_fusion_mode": args.context_geo_fusion_mode,
        },
        "rank_sharpening": {
            "clip_profile": args.clip_profile,
            "prototype_ce_weight": args.prototype_ce_weight,
            "prototype_ce_start_epoch": args.prototype_ce_start_epoch,
            "objective": args.rank_objective,
            "profile": args.rank_profile,
            "weight": args.rank_sharp_weight,
            "margin": args.rank_sharp_margin,
            "topk": args.rank_sharp_topk,
            "effective_topk": _effective_rank_topk(args, num_classes["species"]),
            "dynamic_topk_ratio": args.rank_dynamic_topk_ratio,
            "dynamic_topk_min": args.rank_dynamic_topk_min,
            "dynamic_topk_max": args.rank_dynamic_topk_max,
            "score_scale": args.rank_sharp_score_scale,
            "softplus_tau": args.rank_sharp_softplus_tau,
            "start_epoch": args.rank_sharp_start_epoch,
            "scopes": args.rank_sharp_scopes,
            "scope_weights": args.rank_sharp_scope_weights,
            "adaptive_hardness": bool(args.rank_adaptive_hardness),
            "adaptive_center": args.rank_adaptive_center,
            "adaptive_width": args.rank_adaptive_width,
            "adaptive_min_weight": args.rank_adaptive_min_weight,
            "top1_guard_weight": args.rank_top1_guard_weight,
            "top1_guard_margin": args.rank_top1_guard_margin,
        },
        "ggt_guided_semantic_alignment": {
            "enabled": bool(args.use_ggt_msi_teacher),
            "checkpoint": args.ggt_msi_teacher_checkpoint,
            "guide_load_report": teacher.load_report if teacher is not None else {},
            "kl_weight": args.ggt_teacher_kl_weight,
            "feature_weight": args.ggt_teacher_feature_weight,
            "temperature": args.ggt_teacher_temperature,
            "geo_fusion_mode": args.ggt_msi_teacher_geo_fusion_mode,
            "applies_to": "MSI only; frozen GGTCLIP-MSI retrieval/embedding semantic guide",
            "inference_policy": "training-only guide; final inference and V0B/MoE fusion use the self MSI encoder output only",
        },
        "msi_branch_alignment": {
            "enabled": bool(args.modality == "msi" and args.use_msi_branch_alignment),
            "semclip_variant": args.msi_semclip_variant,
            "trait_tokens": bool(args.modality == "msi" and args.use_msi_trait_tokens),
            "band_stat_tokens": bool(args.modality == "msi" and args.use_msi_band_stat_tokens),
            "gate_mode": args.msi_branch_gate_mode,
            "spectral_weight": args.msi_branch_spectral_weight,
            "decur_weight": args.msi_branch_decur_weight,
            "preserve_weight": args.msi_branch_preserve_weight,
            "delta_scale_init": args.msi_branch_delta_scale_init,
            "delta_scale_max": args.msi_branch_delta_scale_max,
            "reliability_temperature": args.msi_branch_reliability_temperature,
            "min_main_weight": args.msi_branch_min_main_weight,
            "min_spectral_weight": args.msi_branch_min_spectral_weight,
            "max_decur_weight": args.msi_branch_max_decur_weight,
            "semantic_fusion_mode": args.msi_semantic_fusion_mode,
            "semantic_decur_residual_init": args.msi_semantic_decur_residual_init,
            "semantic_decur_residual_max": args.msi_semantic_decur_residual_max,
            "semantic_spectral_residual_init": args.msi_semantic_spectral_residual_init,
            "semantic_spectral_residual_max": args.msi_semantic_spectral_residual_max,
            "input_norm": args.msi_input_norm,
            "decur_input_norm": args.msi_decur_input_norm,
            "semantic_late_interaction": {
                "enabled": bool(args.modality == "msi" and args.use_msi_semantic_late_interaction),
                "retrieval_weight": args.msi_late_interaction_weight,
                "loss_weight": args.msi_late_interaction_loss_weight,
                "policy": "Text-conditioned MSI spectral token reader used as a candidate-ranking residual.",
            },
            "multi_view_retrieval": {
                "weight": args.msi_multi_view_retrieval_weight,
                "loss_weight": args.msi_multi_view_loss_weight,
                "spectral_weight": args.msi_multi_view_spectral_weight,
                "decur_weight": args.msi_multi_view_decur_weight,
                "policy": "MSI v9 candidate-coverage residual: blend fused, spectral-main, DeCUR, and late-interaction retrieval logits; optional batch CE trains the same multiview path.",
            },
            "dual_path_late_fusion": {
                "enabled": bool(args.modality == "msi" and args.msi_semclip_variant == "dual_path_late_fusion"),
                "logit_fusion_mode": args.msi_logit_fusion_mode,
                "decur_logit_weight": args.msi_decur_logit_weight,
                "spectral_logit_weight": args.msi_spectral_logit_weight,
                "main_logit_weight": args.msi_main_logit_weight,
                "dual_anchor": args.msi_dual_anchor,
                "confidence_gate_scale": args.msi_confidence_gate_scale,
                "confidence_gate_bias": args.msi_confidence_gate_bias,
                "fused_loss_weight": args.msi_dual_fused_loss_weight,
                "decur_loss_weight": args.msi_dual_decur_loss_weight,
                "spectral_loss_weight": args.msi_dual_spectral_loss_weight,
                "rank_target": args.msi_rank_target,
                "policy": "Spectral-main is the MSI anchor; DeCUR is an auxiliary semantic stabilizer; fusion happens at retrieval-logit level.",
            },
            "policy": "MSI-specific semantic alignment; legacy mode uses fused embedding, dual_path_late_fusion uses retrieval-logit evidence fusion.",
        },
        "rgb_anchor": {
            "weight": args.rgb_anchor_weight,
            "applies_to": "DINOv3-NIR spectral residual optical runs when image encoder returns rgb_anchor_loss",
        },
        "center_pooling": {
            "optical_enabled": bool(args.modality == "optical" and args.use_optical_center_pool),
            "optical_strength": args.optical_center_pool_strength,
            "optical_residual_scale": args.optical_center_pool_residual_scale,
            "msi_enabled": bool(args.modality == "msi" and args.use_msi_center_pool),
            "msi_strength": args.msi_center_pool_strength,
            "msi_residual_scale": args.msi_center_pool_residual_scale,
            "sar_enabled": bool(args.modality == "sar" and args.use_sar_center_pool),
            "sar_strength": args.sar_center_pool_strength,
            "sar_residual_scale": args.sar_center_pool_residual_scale,
            "policy": "Optional point-label center evidence residual; disabled by default outside explicit ablations.",
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "extra_test_metrics": extra_test_metrics,
        "history": history,
        "dimension_policy": dimension_policy,
        "sar_input_policy": {
            "resize_mode": args.sar_resize_mode,
            "train_rotate90": bool(args.sar_train_rotate90),
            "rotate_after_resize": bool(args.sar_rotate_after_resize),
            "baseline_feature_projector": bool(args.sar_baseline_feature_projector),
            "no_effb0_baseline_init": bool(args.no_effb0_baseline_init),
            "init_policy": (
                "ImageNet EfficientNet-B0 only"
                if args.no_effb0_baseline_init
                else "EffNet SAR classifier checkpoint warm-start"
            ),
        } if args.modality == "sar" else {},
        "parameter_breakdown": model.parameter_breakdown(),
        "image_encoder_init_report": image_encoder_init_report,
        "ggt_context_load_report": model.context_encoder.load_report,
        "image_geo_load_report": model.image_geo_fusion.load_report if model.image_geo_fusion is not None else {},
        "config": serializable_config(args),
    }
    for root in (exp_dir, ckpt_dir):
        with open(os.path.join(root, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)
        write_summary(os.path.join(root, "summary.md"), metrics)
    with open(os.path.join(exp_dir, "text_queries.json"), "w", encoding="utf-8") as f:
        json.dump(text_queries, f, indent=2, ensure_ascii=False)
    test_ret_sp = test_metrics["retrieval"]["levels"]["species"]["top1"]
    test_ret_sp5 = test_metrics["retrieval"]["levels"]["species"]["top5"]
    test_cal_sp = test_metrics["calibrated"]["levels"]["species"]["top1"]
    print(
        f"[Done] best_epoch={best_epoch} val_ret_sp={best_metric:.2f} "
        f"test_ret_sp={test_ret_sp:.2f} test_ret_sp5={test_ret_sp5:.2f} "
        f"cal_sp_diag={test_cal_sp:.2f}"
    )
    for name, extra in extra_test_metrics.items():
        sp = extra.get("retrieval", {}).get("levels", {}).get("species", {}).get("top1", 0.0)
        print(f"[ExtraTest] {name} retrieval_sp={sp:.2f}")
    print(f"[Saved] {ckpt_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Single-modal ForestCLIP SemCLIP InfoNCE training")
    p.add_argument("--modality", choices=["optical", "msi", "sar"], required=True)
    p.add_argument("--train_csv", default=DEFAULT_TRAIN_CSV)
    p.add_argument("--val_csv", default=DEFAULT_VAL_CSV)
    p.add_argument("--test_csv", default=DEFAULT_TEST_CSV)
    p.add_argument("--extra_test_csv", default="")
    p.add_argument("--extra_test_name", default="")
    p.add_argument("--image_root", default=DEFAULT_IMAGE_ROOT)
    p.add_argument("--label_root", default=DEFAULT_LABEL_ROOT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT_ROOT)
    p.add_argument("--exp_root", default=DEFAULT_EXP_ROOT)
    p.add_argument("--exp_tag", default="")
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)
    p.add_argument("--max_extra_test_samples", type=int, default=None)

    p.add_argument("--remoteclip_checkpoint", default=DEFAULT_REMOTECLIP)
    p.add_argument("--convnext_checkpoint", default=DEFAULT_CONVNEXT)
    p.add_argument("--decur_checkpoint", default=DEFAULT_DECUR_MSI_CKPT)
    p.add_argument("--effb0_sar_checkpoint", default=DEFAULT_EFFB0_SAR_CKPT)
    p.add_argument("--ggt_checkpoint", default=DEFAULT_GGT)
    p.add_argument("--clip_model", default=DEFAULT_CLIP_MODEL)
    p.add_argument("--species_profile_path", default=DEFAULT_SPECIES_PROFILE)
    p.add_argument("--local_files_only", action="store_true", default=True)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--input_size", type=int, default=224)
    p.add_argument("--embed_dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--image_lr", type=float, default=4e-5)
    p.add_argument("--projector_lr", type=float, default=2e-4)
    p.add_argument("--text_lr", type=float, default=8e-6)
    p.add_argument("--geo_lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_epochs", type=int, default=4)
    p.add_argument("--early_stopping_patience", type=int, default=10)
    p.add_argument("--plateau_patience", type=int, default=4)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    p.add_argument("--prototype_batch_size", type=int, default=128)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no_multi_positive", action="store_true")
    p.add_argument("--w_hce", type=float, default=0.0)
    p.add_argument("--clip_weight", type=float, default=1.0)
    p.add_argument("--prototype_ce_weight", type=float, default=0.0,
                   help="CE over full frozen text prototypes; directly matches retrieval Top-1 evaluation.")
    p.add_argument(
        "--expected_test_samples",
        type=int,
        default=4551,
        help="Abort formal evaluation unless the usable test set matches this fixed manifest size.",
    )
    p.add_argument("--prototype_ce_start_epoch", type=int, default=2)
    p.add_argument(
        "--clip_profile",
        choices=[
            "manual",
            "frozen_ggt_top1",
            "semantic_alignment_infonce_taxonomy",
            "semantic_alignment_taxonomy",
            "semantic_alignment",
            "semantic_alignment_prototype_only",
            "ce_clip_llm",
        ],
        default="manual",
        help=(
            "Preset for frozen-GGT short-prompt CLIP alignment. "
            "semantic_alignment disables classifier loss and selects only by "
            "text-prototype retrieval."
        ),
    )
    p.add_argument(
        "--rank_sharp_weight",
        type=float,
        default=0.0,
        help="Optional taxonomy-aware retrieval ranking loss weight. Keeps CLIP InfoNCE as the main objective.",
    )
    p.add_argument(
        "--rank_profile",
        choices=["manual", "adaptive_rank", "adaptive_200"],
        default="manual",
        help="Opt-in rank presets. manual preserves existing behavior; adaptive_rank is safe for 50/200; adaptive_200 is an alias.",
    )
    p.add_argument(
        "--rank_objective",
        choices=[
            "true_topk_coverage",
            "topk_coverage",
            "top1_sharpen",
            "msi_species_topk",
            "msi_top1_topk_guard",
            "msi_hier_topk",
            "msi_late_topk",
            "msi_late_top1_topk_guard",
            "msi_late_top1_hier_guard",
            "msi_spectral_top1_hier_guard",
            "msi_listwise_hier_guard",
            "sar_stable_topk",
            "sar_listwise_topk_guard",
        ],
        default="true_topk_coverage",
        help=(
            "true_topk_coverage only protects true species Top-K inclusion; "
            "topk_coverage is the legacy taxonomy-related candidate objective; "
            "top1_sharpen keeps the old hard-negative Top-1 objective; "
            "msi_species_topk focuses MSI on true-species candidate coverage; "
            "msi_top1_topk_guard adds a weak Top-1 guard for MSI; "
            "msi_late_topk uses the text-conditioned late-interaction retrieval logits; "
            "msi_late_top1_topk_guard adds the MSI Top-1 guard on late/multiview logits; "
            "msi_late_top1_hier_guard preserves Top-1 while improving MSI Top-5 hierarchy coverage; "
            "msi_spectral_top1_hier_guard applies that guard to the spectral-main MSI embedding without logit fusion; "
            "msi_listwise_hier_guard adds soft list-wise genus/family/species mass coverage for MSI; "
            "sar_listwise_topk_guard is the conservative SAR list-wise Top-K variant; "
            "msi_hier_topk and sar_stable_topk are modality-adaptive Top-K objectives."
        ),
    )
    p.add_argument("--rank_sharp_margin", type=float, default=0.05)
    p.add_argument("--rank_sharp_topk", type=int, default=5,
                   help="Rank barrier Top-K. Set <=0 to use dynamic Top-K from class count.")
    p.add_argument("--rank_dynamic_topk_ratio", type=float, default=0.025,
                   help="Dynamic Top-K ratio when rank_sharp_topk <= 0; 0.025 gives K=5 for 200 classes before min/max.")
    p.add_argument("--rank_dynamic_topk_min", type=int, default=5)
    p.add_argument("--rank_dynamic_topk_max", type=int, default=8)
    p.add_argument("--rank_sharp_score_scale", type=float, default=10.0,
        help="Scale cosine retrieval scores before true_topk_coverage ranking, roughly matching CLIP logit scale.")
    p.add_argument("--rank_sharp_softplus_tau", type=float, default=0.02)
    p.add_argument("--rank_sharp_start_epoch", type=int, default=3)
    p.add_argument("--rank_sharp_curriculum_epochs", type=int, default=10,
        help="Epochs over which the rank margin grows from 0 to target")
    p.add_argument("--rank_sharp_scopes", default="topk")
    p.add_argument("--rank_sharp_scope_weights", default="1.0")
    p.add_argument("--rank_adaptive_hardness", action="store_true",
                   help="Weight true_topk_coverage by near-boundary hardness; useful for weak SAR retrieval.")
    p.add_argument("--rank_adaptive_center", type=float, default=0.30,
                   help="Unscaled top-k barrier gap where adaptive rank is strongest.")
    p.add_argument("--rank_adaptive_width", type=float, default=0.25,
                   help="Unscaled width around rank_adaptive_center.")
    p.add_argument("--rank_adaptive_min_weight", type=float, default=0.25,
                   help="Minimum adaptive rank weight for very easy or very hard examples.")
    p.add_argument("--rank_top1_guard_weight", type=float, default=0.25,
                   help="For msi_top1_topk_guard: relative weight of the hardest-negative Top-1 guard.")
    p.add_argument("--rank_top1_guard_margin", type=float, default=0.01,
                   help="For msi_top1_topk_guard: unscaled margin for the hardest-negative guard.")
    p.add_argument("--rank_listwise_weight", type=float, default=0.35,
                   help="For list-wise rank objectives: relative soft hierarchy/prototype mass coverage weight.")
    p.add_argument("--rank_listwise_temperature", type=float, default=0.08,
                   help="Temperature for list-wise hierarchy mass objective.")
    p.add_argument("--rank_loss_transform",
                   choices=["none", "log1p", "sqrt", "square", "square_log1p"],
                   default="none",
                   help="Optional nonlinear transform applied before rank_sharp_weight scaling.")
    p.add_argument("--rank_loss_transform_tau", type=float, default=0.10)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--use_ggt_msi_teacher", action="store_true",
                   help="MSI only: add frozen GGTCLIP-MSI retrieval/embedding distillation during training.")
    p.add_argument("--ggt_msi_teacher_checkpoint", default=DEFAULT_GGT_MSI_TEACHER_CKPT)
    p.add_argument("--ggt_teacher_kl_weight", type=float, default=0.0)
    p.add_argument("--ggt_teacher_feature_weight", type=float, default=0.0)
    p.add_argument("--ggt_teacher_temperature", type=float, default=0.07)
    p.add_argument("--ggt_msi_teacher_geo_fusion_mode", choices=["ggt_concat", "residual"], default="ggt_concat")
    p.add_argument("--selection_source", choices=["auto", "calibrated", "retrieval"], default="retrieval")
    p.add_argument("--selection_topk", choices=["top1", "top5", "composite"], default="top1")
    p.add_argument("--selection_top5_weight", type=float, default=0.20,
                   help="When selection_topk=composite, select by species Top1 + weight * species Top5 on validation.")
    p.add_argument(
        "--prompt_style",
        choices=["sentence", "ggt", "taxonomy", "description", "taxonomy_description", "concise_ecocarbon"],
        default="sentence",
    )
    p.add_argument(
        "--text_context_mode",
        choices=[
            "taxonomy",
            "description",
            "taxonomy_description",
            "concise_ecocarbon",
            "sentence",
            "ggt",
            "forest_rich",
            "forest_rich_fusion",
            "rich",
            "rich_fusion",
            "forest_rich_optical",
            "rich_optical",
            "forest_rich_msi",
            "rich_msi",
            "forest_rich_sar",
            "rich_sar",
            "forest_rich_geo",
            "rich_geo",
            "geo_rich",
            "compact_forest",
            "compact_fusion",
            "forest_compact",
            "compact",
            "compact_optical",
            "compact_forest_optical",
            "compact_msi",
            "compact_forest_msi",
            "compact_sar",
            "compact_forest_sar",
            "compact_geo",
            "compact_forest_geo",
            "compact_ensemble",
            "compact_ensemble_fusion",
            "compact_ensemble_optical",
            "compact_ensemble_msi",
            "compact_ensemble_sar",
            "compact_ensemble_geo",
            "clip_compact",
            "clip_compact_fusion",
            "clip_compact_optical",
            "clip_compact_msi",
            "clip_compact_sar",
            "clip_compact_geo",
        ],
        default="taxonomy",
    )
    p.add_argument("--taxonomy_weight", type=float, default=1.0)
    p.add_argument("--description_weight", type=float, default=0.0)
    p.add_argument("--tune_text", choices=["frozen", "last1", "last2", "full"], default="last1")
    p.add_argument("--tune_geo", choices=["frozen", "proj", "full"], default="full")
    p.add_argument("--use_encoder_geo", action="store_true")
    p.add_argument("--geo_scale_init", type=float, default=0.08)
    p.add_argument("--geo_scale_max", type=float, default=0.30)
    p.add_argument("--use_context_geo", action="store_true")
    p.add_argument("--context_geo_fusion_mode", choices=["ggt_concat", "residual"], default="ggt_concat")
    p.add_argument("--use_text_adapter", action="store_true",
                   help="Apply a frozen-GGT bounded residual text adapter to text prototypes.")
    p.add_argument("--text_adapter_checkpoint", default="",
                   help="Checkpoint from train_text_adapter_200sp.py containing text_adapter_state_dict.")
    p.add_argument("--text_adapter_hidden_dim", type=int, default=128)
    p.add_argument("--text_adapter_dropout", type=float, default=0.10)
    p.add_argument("--text_adapter_alpha_init", type=float, default=0.03)
    p.add_argument("--text_adapter_alpha_max", type=float, default=0.15)
    p.add_argument("--text_adapter_trainable", action="store_true",
                   help="Allow 50-species CLIP runs to fine-tune the loaded text adapter. Default keeps it frozen.")
    p.add_argument("--no_image_geo_fusion", action="store_true")
    p.add_argument("--image_geo_fusion_mode", choices=["ggt_concat", "residual"], default="ggt_concat")
    p.add_argument("--unfreeze_image_geo_auxiliary", action="store_true")
    p.add_argument(
        "--image_projector_type",
        choices=["mlp", "linear", "identity", "residual_mlp", "semantic_residual"],
        default="mlp",
    )

    p.add_argument("--optical_backbone", choices=["remoteclip_nir", "convnext_nir", "dinov3_nir"],
                   default="remoteclip_nir")
    p.add_argument("--optical_feature_dim", type=int, default=768)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--optical_unfreeze_blocks", type=int, default=0)
    p.add_argument("--convnext_variant", choices=["convnext_tiny", "convnext_small"], default="convnext_tiny")
    p.add_argument("--convnext_train_mode", choices=["frozen", "last_stage", "last2_stages", "full"], default="last2_stages")
    p.add_argument("--dinov3_checkpoint", default=DEFAULT_DINOV3_VITL16_DIR)
    p.add_argument("--dinov3_model_name", choices=sorted(DINOV3_MODEL_NAMES),
                   default="vit_large_patch16_dinov3.sat493m")
    p.add_argument("--dinov3_train_mode", choices=["frozen", "lora", "last_blocks", "full"], default="lora")
    p.add_argument("--image_encoder_init_checkpoint", default="",
                   help="Optional pure-image encoder checkpoint used to initialize model.image_encoder before SemCLIP training.")
    p.add_argument(
        "--semantic_feature_export_dir",
        default="",
        help="Optional directory for deterministic no-Geo 512-D train/val/test semantic exports.",
    )
    p.add_argument(
        "--export_only_checkpoint",
        default="",
        help="Load a complete SemAlign checkpoint, export deterministic semantic features, and skip training.",
    )
    p.add_argument("--no_nir", action="store_true")
    p.add_argument("--spectral_alpha_init", type=float, default=0.10)
    p.add_argument("--spectral_alpha_max", type=float, default=0.60)
    p.add_argument("--nir_fusion_mode", choices=["legacy_gate", "spectral_residual"], default="legacy_gate")
    p.add_argument("--use_nir_indices", action="store_true")
    p.add_argument("--disable_nir_indices", action="store_true")
    p.add_argument("--rgb_anchor_weight", type=float, default=0.0)
    p.add_argument("--spectral_hidden_dim", type=int, default=64)
    p.add_argument("--nir_dropout_prob", type=float, default=0.10)
    p.add_argument("--use_optical_center_pool", action="store_true")
    p.add_argument("--optical_center_pool_strength", type=float, default=0.20)
    p.add_argument("--optical_center_pool_residual_scale", type=float, default=0.05)

    p.add_argument("--msi_pixel_embed_dim", type=int, default=256)
    p.add_argument("--perceiver_queries", type=int, default=4)
    p.add_argument("--perceiver_layers", type=int, default=2)
    p.add_argument("--perceiver_heads", type=int, default=4)
    p.add_argument("--band_dropout", type=float, default=0.02)
    p.add_argument("--index_dropout", type=float, default=0.01)
    p.add_argument("--spectral_noise_std", type=float, default=0.002)
    p.add_argument("--decur_alpha_init", type=float, default=0.20)
    p.add_argument("--decur_alpha_max", type=float, default=0.35)
    p.add_argument("--decur_train_mode", choices=["frozen", "lora", "layer4", "layer3", "full"], default="lora")
    p.add_argument("--decur_lora_r", type=int, default=4)
    p.add_argument("--decur_lora_alpha", type=float, default=8.0)
    p.add_argument("--decur_lora_dropout", type=float, default=0.05)
    p.add_argument("--decur_lora_scope", choices=["layer4", "layer3_layer4", "all"], default="layer3_layer4")
    p.add_argument("--no_decur_aux", action="store_true")
    p.add_argument("--only_decur", action="store_true")
    p.add_argument("--no_indices", action="store_true")
    p.add_argument("--no_multiscale", action="store_true")
    p.add_argument("--use_msi_center_pool", action="store_true")
    p.add_argument("--msi_center_pool_strength", type=float, default=0.35)
    p.add_argument("--msi_center_pool_residual_scale", type=float, default=0.15)
    p.add_argument("--use_msi_center_input_prior", action="store_true")
    p.add_argument("--msi_center_input_strength", type=float, default=0.12)
    p.add_argument("--use_msi_center_token_dropout", action="store_true")
    p.add_argument("--msi_center_token_dropout", type=float, default=0.08)
    p.add_argument("--use_msi_trait_tokens", action="store_true")
    p.add_argument("--use_msi_band_stat_tokens", action="store_true",
                   help="MSI v8: append explicit band-group statistic tokens to the spectral token set.")
    p.add_argument("--msi_input_norm", choices=["clip_0_10000", "raw", "ggt_minmax"], default="clip_0_10000")
    p.add_argument("--msi_decur_input_norm", choices=["same", "clip_0_10000", "raw", "ggt_minmax"], default="same")
    p.add_argument("--use_msi_branch_alignment", action="store_true")
    p.add_argument("--msi_branch_gate_mode", choices=["mlp", "prototype_confidence"], default="mlp")
    p.add_argument("--msi_branch_spectral_weight", type=float, default=0.0)
    p.add_argument("--msi_branch_decur_weight", type=float, default=0.0)
    p.add_argument("--msi_branch_preserve_weight", type=float, default=0.0)
    p.add_argument("--msi_preserve_loss_transform",
                   choices=["none", "log1p", "sqrt", "square", "square_log1p"],
                   default="none")
    p.add_argument("--msi_preserve_loss_transform_tau", type=float, default=0.10)
    p.add_argument("--msi_branch_delta_scale_init", type=float, default=0.08)
    p.add_argument("--msi_branch_delta_scale_max", type=float, default=0.20)
    p.add_argument("--msi_branch_reliability_temperature", type=float, default=1.0)
    p.add_argument("--msi_branch_min_main_weight", type=float, default=0.0)
    p.add_argument("--msi_branch_min_spectral_weight", type=float, default=0.0)
    p.add_argument("--msi_branch_max_decur_weight", type=float, default=1.0)
    p.add_argument("--msi_semantic_fusion_mode",
                   choices=["branch_delta", "spectral_anchor_decur_residual", "spectral_feature_anchor_decur_residual"],
                   default="branch_delta",
                   help="MSI SemCLIP branch fusion. spectral_feature_anchor_decur_residual uses PixelSpectral/Perceiver as the CLIP anchor and adds only bounded DeCUR residual evidence.")
    p.add_argument("--msi_semantic_decur_residual_init", type=float, default=0.04)
    p.add_argument("--msi_semantic_decur_residual_max", type=float, default=0.12)
    p.add_argument("--msi_semantic_spectral_residual_init", type=float, default=0.0)
    p.add_argument("--msi_semantic_spectral_residual_max", type=float, default=0.06)
    p.add_argument("--use_msi_semantic_late_interaction", action="store_true",
                   help="MSI v8: use text-conditioned spectral token late interaction for candidate ranking.")
    p.add_argument("--msi_late_interaction_weight", type=float, default=0.0,
                   help="Weight of late-interaction logits added to prototype retrieval at eval/rank time.")
    p.add_argument("--msi_late_interaction_loss_weight", type=float, default=0.0,
                   help="Auxiliary batch-level CE weight for text-conditioned MSI token logits.")
    p.add_argument("--msi_multi_view_retrieval_weight", type=float, default=0.0,
                   help="MSI v9: blend spectral/decur branch retrieval logits into final prototype retrieval.")
    p.add_argument("--msi_multi_view_loss_weight", type=float, default=0.0,
                   help="MSI v9: auxiliary batch CE on the same multiview retrieval logits.")
    p.add_argument("--msi_multi_view_spectral_weight", type=float, default=0.5)
    p.add_argument("--msi_multi_view_decur_weight", type=float, default=0.25)
    p.add_argument("--msi_semclip_variant",
                   choices=["legacy", "dual_path_late_fusion", "sharp_broad"],
                   default="legacy",
                   help="MSI-only SemCLIP wrapper. sharp_broad keeps spectral-main Top-1 and adds bounded broad Top-5 residual logits.")
    p.add_argument("--msi_logit_fusion_mode", choices=["fixed", "confidence", "top1_preserve"], default="fixed")
    p.add_argument("--msi_decur_logit_weight", type=float, default=0.10)
    p.add_argument("--msi_spectral_logit_weight", type=float, default=0.28)
    p.add_argument("--msi_main_logit_weight", type=float, default=0.62)
    p.add_argument("--msi_dual_anchor", choices=["spectral_main", "spectral", "decur"], default="spectral_main",
                   help="MSI dual-path anchor. spectral_main preserves the project mainline: spectral encoder output is the final image embedding; DeCUR is auxiliary.")
    p.add_argument("--msi_confidence_gate_scale", type=float, default=8.0)
    p.add_argument("--msi_confidence_gate_bias", type=float, default=0.0)
    p.add_argument("--msi_top1_preserve_bias", type=float, default=0.015,
                   help="For MSI top1_preserve logit fusion: add a small bias to the spectral-main anchor Top-1 class after auxiliary fusion.")
    p.add_argument("--msi_dual_fused_loss_weight", type=float, default=0.30,
                   help="MSI v11: batch InfoNCE weight on the same DeCUR+spectral fused logits used for retrieval.")
    p.add_argument("--msi_dual_decur_loss_weight", type=float, default=0.08)
    p.add_argument("--msi_dual_spectral_loss_weight", type=float, default=0.32)
    p.add_argument("--msi_rank_target", choices=["final", "main", "spectral", "decur", "retrieval"], default="final",
                   help="MSI rank-loss target feature/logits. retrieval applies rank to the final prototype retrieval logits used at evaluation.")
    p.add_argument("--msi_broad_decur_weight", type=float, default=0.35)
    p.add_argument("--msi_broad_spectral_weight", type=float, default=0.25)
    p.add_argument("--msi_broad_late_weight", type=float, default=0.20)
    p.add_argument("--msi_broad_residual_scale_init", type=float, default=0.12)
    p.add_argument("--msi_broad_residual_scale_max", type=float, default=0.32)
    p.add_argument("--msi_broad_top1_bias", type=float, default=0.018)
    p.add_argument("--msi_broad_gate_temperature", type=float, default=0.08)
    p.add_argument("--msi_broad_loss_weight", type=float, default=0.0)
    p.add_argument("--msi_broad_top5_weight", type=float, default=0.14)
    p.add_argument("--msi_broad_hier_weight", type=float, default=0.08)
    p.add_argument("--msi_broad_preserve_weight", type=float, default=0.10)
    p.add_argument("--msi_broad_entropy_weight", type=float, default=0.015)
    p.add_argument("--msi_broad_loss_temperature", type=float, default=0.07)

    p.add_argument("--sar_feature_dim", type=int, default=1280)
    p.add_argument("--sar_tune_mode", choices=["full", "full_last", "tail", "head"], default="full")
    p.add_argument("--no_speckle_norm", action="store_true")
    p.add_argument("--no_effb0_baseline_init", action="store_true")
    p.add_argument("--sar_resize_mode", choices=["bicubic", "bilinear"], default="bicubic")
    p.add_argument("--sar_train_rotate90", action="store_true")
    p.add_argument("--sar_rotate_after_resize", action="store_true")
    p.add_argument("--sar_baseline_feature_projector", action="store_true")
    p.add_argument("--use_decur_sar", action="store_true")
    p.add_argument("--use_sar_center_pool", action="store_true")
    p.add_argument("--sar_center_pool_strength", type=float, default=0.16)
    p.add_argument("--sar_center_pool_residual_scale", type=float, default=0.035)
    return p


def apply_clip_profile(args: argparse.Namespace) -> argparse.Namespace:
    """Apply compact frozen-GGT CLIP presets for Top1-oriented retrieval.

    The profile keeps the text tower frozen and specializes only the visual
    side: residual projector + batch InfoNCE + full-prototype CE + small HCE.
    """
    profile = str(getattr(args, "clip_profile", "manual"))
    if profile not in {
        "frozen_ggt_top1", "semantic_alignment_infonce_taxonomy",
        "semantic_alignment_taxonomy", "semantic_alignment", "ce_clip_llm",
        "semantic_alignment_prototype_only",
    }:
        return args
    modality = str(args.modality).lower()
    context = {
        "optical": "compact_ensemble_optical",
        "msi": "compact_ensemble_msi",
        "sar": "compact_ensemble_sar",
    }.get(modality, "compact_ensemble")
    args.tune_text = "frozen"
    args.tune_geo = "frozen"
    args.use_context_geo = False
    args.use_encoder_geo = False
    args.no_image_geo_fusion = True
    args.text_context_mode = context
    args.prompt_style = "sentence"
    args.taxonomy_weight = 0.72
    args.description_weight = 0.28
    args.use_text_adapter = False
    args.text_adapter_trainable = False
    args.image_projector_type = (
        "residual_mlp"
        if profile == "semantic_alignment_infonce_taxonomy"
        else "semantic_residual"
    )
    if profile in {"semantic_alignment_infonce_taxonomy", "semantic_alignment_taxonomy"}:
        args.text_context_mode = "taxonomy"
        args.taxonomy_weight = 1.0
        args.description_weight = 0.0
    if profile in {
        "semantic_alignment_infonce_taxonomy", "semantic_alignment_taxonomy", "semantic_alignment",
        "semantic_alignment_prototype_only"
    }:
        # Formal CLIP setting: no classifier head participates in either the
        # objective or checkpoint selection. PrototypeCE is supervised
        # image-to-text matching over the complete frozen prompt bank.
        args.w_hce = 0.0
        args.clip_weight = 1.0
        if args.prototype_ce_weight <= 0:
            args.prototype_ce_weight = 0.35 if modality in {"optical", "msi"} else 0.25
        if profile == "semantic_alignment_infonce_taxonomy":
            args.prototype_ce_weight = 0.0
        elif profile == "semantic_alignment_prototype_only":
            args.clip_weight = 0.0
            args.prototype_ce_weight = 1.0
        args.prototype_ce_start_epoch = 1
        args.selection_source = "retrieval"
    elif profile == "ce_clip_llm":
        # CE-dominant semantic grounding: keep species discrimination as the
        # main task, and use lightweight CLIP alignment for LLM-facing features.
        args.clip_weight = 0.15
        if args.w_hce <= 0:
            args.w_hce = 1.0
        if args.prototype_ce_weight <= 0:
            args.prototype_ce_weight = 0.35 if modality in {"optical", "msi"} else 0.25
        args.prototype_ce_start_epoch = 1
        # Keep the LLM-facing retrieval feature as an explicit alignment
        # metric, while selecting checkpoints by the CE-calibrated classifier.
        # A frozen text prototype bank should regularize, not replace, the
        # stronger modality-specific decision boundary.
        args.selection_source = "calibrated"
    else:
        args.clip_weight = 1.0
        if args.w_hce <= 0:
            args.w_hce = 0.20 if modality == "msi" else 0.18
        if args.prototype_ce_weight <= 0:
            args.prototype_ce_weight = 0.38 if modality in {"optical", "msi"} else 0.26
        args.prototype_ce_start_epoch = max(1, int(args.prototype_ce_start_epoch))
    args.rank_profile = "manual"
    args.rank_sharp_weight = 0.0
    if profile not in {
        "ce_clip_llm", "semantic_alignment_infonce_taxonomy",
        "semantic_alignment_taxonomy", "semantic_alignment",
        "semantic_alignment_prototype_only",
    }:
        args.selection_source = "retrieval"
    args.selection_topk = "top1"
    if modality == "msi":
        args.msi_broad_loss_weight = 0.0
        args.msi_branch_spectral_weight = 0.0
        args.msi_branch_decur_weight = 0.0
        args.msi_branch_preserve_weight = 0.0
        args.msi_late_interaction_loss_weight = 0.0
        args.msi_multi_view_loss_weight = 0.0
    return args


def apply_rank_profile(args: argparse.Namespace) -> argparse.Namespace:
    """Apply explicit rank presets without changing historical/manual runs."""
    if args.rank_profile not in {"adaptive_rank", "adaptive_200"}:
        return args
    # Adaptive rank: keep rank subordinate to InfoNCE, focus on near Top-K
    # boundary samples, and avoid aggressive Top-1 reshaping.
    args.rank_adaptive_hardness = True
    args.rank_sharp_topk = -1
    args.rank_dynamic_topk_ratio = 0.05
    args.rank_dynamic_topk_min = 5
    args.rank_dynamic_topk_max = 10
    args.rank_sharp_start_epoch = max(int(args.rank_sharp_start_epoch), 6)
    args.rank_sharp_curriculum_epochs = max(int(args.rank_sharp_curriculum_epochs), 12)
    args.rank_loss_transform = "log1p" if args.rank_loss_transform == "none" else args.rank_loss_transform
    args.rank_loss_transform_tau = 0.10
    if args.modality == "optical":
        if args.rank_sharp_weight <= 0:
            args.rank_sharp_weight = 0.015
        args.rank_objective = "true_topk_coverage"
        args.rank_sharp_margin = min(float(args.rank_sharp_margin), 0.025)
        args.rank_sharp_scopes = "topk"
        args.rank_sharp_scope_weights = "1.0"
    elif args.modality == "msi":
        if args.rank_sharp_weight <= 0:
            args.rank_sharp_weight = 0.025
        args.rank_objective = "msi_listwise_hier_guard"
        args.rank_sharp_margin = min(float(args.rank_sharp_margin), 0.030)
        args.rank_sharp_scopes = "topk,genus,family,level0"
        args.rank_sharp_scope_weights = "1.0,0.18,0.14,0.04"
        args.rank_listwise_weight = min(float(args.rank_listwise_weight), 0.22)
        args.rank_listwise_temperature = max(float(args.rank_listwise_temperature), 0.09)
        args.rank_top1_guard_weight = min(float(args.rank_top1_guard_weight), 0.08)
        args.rank_top1_guard_margin = min(float(args.rank_top1_guard_margin), 0.004)
        if getattr(args, "msi_rank_target", "final") == "final":
            args.msi_rank_target = "retrieval"
    elif args.modality == "sar":
        if args.rank_sharp_weight <= 0:
            args.rank_sharp_weight = 0.018
        args.rank_objective = "sar_listwise_topk_guard"
        args.rank_sharp_margin = min(float(args.rank_sharp_margin), 0.020)
        args.rank_sharp_scopes = "topk,family,level0"
        args.rank_sharp_scope_weights = "1.0,0.08,0.04"
        args.rank_listwise_weight = min(float(args.rank_listwise_weight), 0.16)
        args.rank_top1_guard_weight = 0.0
    return args


if __name__ == "__main__":
    train(apply_rank_profile(apply_clip_profile(build_parser().parse_args())))
