"""Aligned multimodal dataset and label utilities for ForestFusion training."""

from __future__ import annotations

import csv
import json
import os
import random
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TVF
from torch.utils.data import Dataset

CSV_LEVELS = ["level0", "level1_family", "level2_genus", "level3_species"]
MODEL_LEVELS = ["level0", "family", "genus", "species"]
DEFAULT_OPT_IMAGE_DIR = "data/forestllava_dataset/遥感影像/光学"
DEFAULT_MSI_IMAGE_DIR = "data/forestllava_dataset/遥感影像/多光谱"
DEFAULT_SAR_IMAGE_DIR = "data/forestllava_dataset/遥感影像/SAR"
DEFAULT_LABEL_ROOT = "data/forestllava_dataset/标签"
DEFAULT_TRAIN_CSV = "data/forestllava_dataset/验证子数据集/validation_train_50species.csv"
DEFAULT_VAL_CSV = "data/forestllava_dataset/验证子数据集/validation_val_50species.csv"
DEFAULT_TEST_CSV = "data/forestllava_dataset/验证子数据集/validation_test_50species.csv"
DEFAULT_GGT_CKPT = "artifacts/pretrained/GGTClip/GGT_6M.pth"
DEFAULT_SPECIES_PROFILE = "data/forestllava_dataset/标签/species_profiles_50.json"


def build_image_index(image_dir: str) -> Dict[str, str]:
    """Index TIFF files by their leading sample ID."""
    index: Dict[str, str] = {}
    if not os.path.isdir(image_dir):
        return index
    for root, _, files in os.walk(image_dir):
        for name in files:
            if not name.lower().endswith(".tif"):
                continue
            sample_id = name.split("_", 1)[0].strip()
            if sample_id and sample_id not in index:
                index[sample_id] = os.path.join(root, name)
    return index


def load_tif(path: str, bands: List[int]) -> np.ndarray:
    """Read selected TIFF bands as float32."""
    import rasterio
    with rasterio.open(path) as src:
        return src.read(bands).astype(np.float32)


class ForestFusionDataset(Dataset):
    """Load aligned O/MSI/SAR images plus 27-dim geo auxiliary."""

    def __init__(
        self,
        csv_path: str,
        max_samples: Optional[int] = None,
        opt_ix: Optional[Dict[str, str]] = None,
        msi_ix: Optional[Dict[str, str]] = None,
        sar_ix: Optional[Dict[str, str]] = None,
        modality_dropout_p: float = 0.0,
        double_drop_p: float = 0.0,
        ensure_at_least: int = 1,
        optical_resize_to: Optional[int] = None,
        disable_optical: bool = False,
        disable_msi: bool = False,
        disable_sar: bool = False,
        training: bool = False,
        train_augment: bool = False,
        aug_rotate90_p: float = 0.5,
        aug_hflip_p: float = 0.3,
        aug_vflip_p: float = 0.3,
        aug_optical_jitter: bool = True,
        aug_rotate90_optical: bool = True,
        aug_rotate90_msi: bool = True,
        aug_rotate90_sar: bool = True,
        aug_flip_optical: bool = True,
        aug_flip_msi: bool = True,
        aug_flip_sar: bool = True,
        mask_images_on_dropout: bool = True,
        protect_optical_dropout: bool = False,
        modality_mask_policy: str = "bernoulli",
        full_modality_probability: float = 0.50,
        label_root: Optional[str] = None,
    ):
        self.label_root = str(label_root) if label_root is not None else DEFAULT_LABEL_ROOT
        self.opt_ix = {} if disable_optical else (opt_ix or build_image_index(DEFAULT_OPT_IMAGE_DIR))
        self.msi_ix = {} if disable_msi else (msi_ix or build_image_index(DEFAULT_MSI_IMAGE_DIR))
        self.sar_ix = {} if disable_sar else (sar_ix or build_image_index(DEFAULT_SAR_IMAGE_DIR))
        self.p_drop = modality_dropout_p
        self.double_drop_p = double_drop_p
        self.ensure_at_least = ensure_at_least
        self.optical_resize_to = int(optical_resize_to) if optical_resize_to else None
        self.disable_optical = disable_optical
        self.disable_msi = disable_msi
        self.disable_sar = disable_sar
        self.training = bool(training)
        self.train_augment = bool(train_augment)
        self.aug_rotate90_p = float(aug_rotate90_p)
        self.aug_hflip_p = float(aug_hflip_p)
        self.aug_vflip_p = float(aug_vflip_p)
        self.aug_optical_jitter = bool(aug_optical_jitter)
        self.aug_rotate90_optical = bool(aug_rotate90_optical)
        self.aug_rotate90_msi = bool(aug_rotate90_msi)
        self.aug_rotate90_sar = bool(aug_rotate90_sar)
        self.aug_flip_optical = bool(aug_flip_optical)
        self.aug_flip_msi = bool(aug_flip_msi)
        self.aug_flip_sar = bool(aug_flip_sar)
        self.mask_images_on_dropout = bool(mask_images_on_dropout)
        self.protect_optical_dropout = bool(protect_optical_dropout)
        if modality_mask_policy not in {"bernoulli", "balanced_subsets"}:
            raise ValueError(f"Unsupported modality_mask_policy={modality_mask_policy}")
        self.modality_mask_policy = str(modality_mask_policy)
        self.full_modality_probability = float(full_modality_probability)
        self.required_mods = 3 - sum([disable_optical, disable_msi, disable_sar])
        self.samples = []
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                sid = str(row.get("sample_id", "")).strip()
                if not sid:
                    continue
                if str(row.get("is_valid", "true")).strip().lower() not in {"true", ""}:
                    continue
                # Keep samples only when every enabled modality has a corresponding image.
                # Count only present, enabled modalities. Incrementing the count
                # for disabled modalities lets a sample with a missing enabled
                # modality pass whenever another modality is disabled.
                available = sum(
                    enabled and sid in index
                    for enabled, index in (
                        (not disable_optical, self.opt_ix),
                        (not disable_msi, self.msi_ix),
                        (not disable_sar, self.sar_ix),
                    )
                )
                if available < self.required_mods:
                    continue
                text_path = os.path.join(self.label_root, f"{sid}.text.json")
                aux_path = os.path.join(self.label_root, f"{sid}.auxiliary.json")
                if not os.path.exists(text_path) or not os.path.exists(aux_path):
                    continue
                self.samples.append({"sample_id": sid, "csv_row": row})
                if max_samples and len(self.samples) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_dropout_mask(self, available: torch.Tensor) -> torch.Tensor:
        if self.modality_mask_policy == "balanced_subsets" and bool(available.all()):
            if random.random() < self.full_modality_probability:
                return available.clone()
            choices = (
                (True, False, False),
                (False, True, False),
                (False, False, True),
                (True, True, False),
                (True, False, True),
                (False, True, True),
            )
            return torch.tensor(random.choice(choices), dtype=torch.bool)
        mask = available.clone()
        idxs = torch.where(mask)[0].tolist()
        droppable = [idx for idx in idxs if not (self.protect_optical_dropout and idx == 0)]
        if len(idxs) <= self.ensure_at_least:
            return mask
        if self.double_drop_p > 0 and len(droppable) >= 2 and random.random() < self.double_drop_p:
            drop_num = min(2, len(idxs) - self.ensure_at_least, len(droppable))
            for idx in random.sample(droppable, drop_num):
                mask[idx] = False
            return mask
        for idx in droppable:
            if mask.sum().item() <= self.ensure_at_least:
                break
            if random.random() < self.p_drop:
                mask[idx] = False
        return mask

    def _load_geo(self, sid: str) -> Tuple[np.ndarray, np.ndarray]:
        geo = np.zeros(27, dtype=np.float32)
        geo_mask = np.zeros(27, dtype=np.float32)
        aux_path = os.path.join(self.label_root, f"{sid}.auxiliary.json")
        if not os.path.exists(aux_path):
            return geo, geo_mask
        with open(aux_path, "r", encoding="utf-8") as f:
            aux = json.load(f)
        fields = [
            "longitude", "latitude", "elevation", "slope", "aspect",
            "soil_moisture_0_5cm", "soil_moisture_5_15cm", "soil_moisture_15_30cm",
        ] + [f"bio{b:02d}" for b in range(1, 20)]
        for i, field in enumerate(fields):
            value = aux.get(field)
            if value is not None:
                geo[i] = float(value)
                geo_mask[i] = 1.0
        return geo, geo_mask

    def _load_optical(self, sid: str, enabled: bool) -> torch.Tensor:
        size = self.optical_resize_to or 100
        if not enabled:
            return torch.zeros(4, size, size, dtype=torch.float32)
        img = load_tif(self.opt_ix[sid], [1, 2, 3, 4]).astype(np.float32)
        tensor = torch.from_numpy(np.clip(img / 255.0, 0.0, 1.0))
        if self.optical_resize_to is not None and tensor.shape[-2:] != (self.optical_resize_to, self.optical_resize_to):
            tensor = TVF.resize(
                tensor,
                [self.optical_resize_to, self.optical_resize_to],
                interpolation=TVF.InterpolationMode.BILINEAR,
                antialias=True,
            )
        return tensor

    @staticmethod
    def _rot90(x: torch.Tensor, k: int) -> torch.Tensor:
        if k <= 0:
            return x
        return torch.rot90(x, k=k, dims=(-2, -1))

    @staticmethod
    def _jitter_optical(optical: torch.Tensor) -> torch.Tensor:
        rgb = optical[:3]
        brightness = torch.empty(1).uniform_(0.9, 1.1).item()
        contrast = torch.empty(1).uniform_(0.95, 1.05).item()
        mean_rgb = rgb.mean()
        out = optical.clone()
        out[:3] = torch.clamp(((rgb - mean_rgb) * contrast + mean_rgb) * brightness, 0.0, 1.0)
        return out

    def _apply_train_aug(
        self,
        opt_img: torch.Tensor,
        msi_img: torch.Tensor,
        sar_img: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not (self.training and self.train_augment):
            return opt_img, msi_img, sar_img
        if torch.rand(()) < self.aug_rotate90_p:
            k = int(torch.randint(1, 4, ()).item())
            if self.aug_rotate90_optical:
                opt_img = self._rot90(opt_img, k)
            if self.aug_rotate90_msi:
                msi_img = self._rot90(msi_img, k)
            if self.aug_rotate90_sar:
                sar_img = self._rot90(sar_img, k)
        if torch.rand(()) < self.aug_hflip_p:
            if self.aug_flip_optical:
                opt_img = TVF.hflip(opt_img)
            if self.aug_flip_msi:
                msi_img = TVF.hflip(msi_img)
            if self.aug_flip_sar:
                sar_img = TVF.hflip(sar_img)
        if torch.rand(()) < self.aug_vflip_p:
            if self.aug_flip_optical:
                opt_img = TVF.vflip(opt_img)
            if self.aug_flip_msi:
                msi_img = TVF.vflip(msi_img)
            if self.aug_flip_sar:
                sar_img = TVF.vflip(sar_img)
        if self.aug_optical_jitter:
            opt_img = self._jitter_optical(opt_img)
        return opt_img.contiguous(), msi_img.contiguous(), sar_img.contiguous()

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.samples[idx]
        sid = item["sample_id"]
        available = torch.tensor([sid in self.opt_ix, sid in self.msi_ix, sid in self.sar_ix], dtype=torch.bool)
        mod_mask = self._sample_dropout_mask(available)

        load_optical = sid in self.opt_ix and (bool(mod_mask[0]) or not self.mask_images_on_dropout)
        load_msi = sid in self.msi_ix and (bool(mod_mask[1]) or not self.mask_images_on_dropout)
        load_sar = sid in self.sar_ix and (bool(mod_mask[2]) or not self.mask_images_on_dropout)
        opt_img = self._load_optical(sid, load_optical)
        msi_img = load_tif(self.msi_ix[sid], list(range(1, 13))) if load_msi else np.zeros((12, 6, 6), dtype=np.float32)
        sar_img = load_tif(self.sar_ix[sid], [1, 2]) if load_sar else np.zeros((2, 6, 6), dtype=np.float32)
        msi_tensor = torch.from_numpy(msi_img).unsqueeze(0)
        sar_tensor = torch.from_numpy(sar_img).unsqueeze(0)
        opt_img, msi_tensor, sar_tensor = self._apply_train_aug(opt_img, msi_tensor, sar_tensor)
        geo, geo_mask = self._load_geo(sid)
        return {
            "optical": opt_img,
            "msi": msi_tensor,
            "sar": sar_tensor,
            "modality_mask": mod_mask,
            "geo": torch.from_numpy(geo),
            "geo_mask": torch.from_numpy(geo_mask),
            "csv_row": item["csv_row"],
        }


def collate_fn(batch: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "optical": torch.stack([b["optical"] for b in batch], dim=0),
        "msi": torch.stack([b["msi"] for b in batch], dim=0),
        "sar": torch.stack([b["sar"] for b in batch], dim=0),
        "modality_mask": torch.stack([b["modality_mask"] for b in batch], dim=0),
        "geo": torch.stack([b["geo"] for b in batch], dim=0),
        "geo_mask": torch.stack([b["geo_mask"] for b in batch], dim=0),
        "csv_rows": [b["csv_row"] for b in batch],
    }


def build_label_mappings_from_rows(rows_list: List[Dict[str, str]]) -> Dict[str, OrderedDict]:
    mappings = {m: OrderedDict() for m in MODEL_LEVELS}
    for row in rows_list:
        for model_key, csv_key in zip(MODEL_LEVELS, CSV_LEVELS):
            name = str(row.get(csv_key, "")).strip()
            if name and name not in mappings[model_key]:
                mappings[model_key][name] = len(mappings[model_key])
    return mappings


def labels_from_batch(rows: List[Dict[str, str]], mappings: Dict[str, Dict[str, int]], device: torch.device) -> Dict[str, torch.Tensor]:
    labels = {m: torch.zeros(len(rows), dtype=torch.long, device=device) for m in MODEL_LEVELS}
    for i, row in enumerate(rows):
        for model_key, csv_key in zip(MODEL_LEVELS, CSV_LEVELS):
            labels[model_key][i] = mappings[model_key].get(str(row.get(csv_key, "")).strip(), 0)
    return labels


def build_species_hierarchy_maps(
    rows_list: List[Dict[str, str]],
    mappings: Dict[str, Dict[str, int]],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Build lookup tables from species indices to genus, family, and level-0 indices."""
    num_species = len(mappings["species"])
    maps = {
        "species_to_genus": torch.full((num_species,), -1, dtype=torch.long, device=device),
        "species_to_family": torch.full((num_species,), -1, dtype=torch.long, device=device),
        "species_to_level0": torch.full((num_species,), -1, dtype=torch.long, device=device),
    }
    for row in rows_list:
        species = str(row.get("level3_species", "")).strip()
        genus = str(row.get("level2_genus", "")).strip()
        family = str(row.get("level1_family", "")).strip()
        level0 = str(row.get("level0", "")).strip()
        if species not in mappings["species"]:
            continue
        sp_idx = mappings["species"][species]
        maps["species_to_genus"][sp_idx] = mappings["genus"].get(genus, -1)
        maps["species_to_family"][sp_idx] = mappings["family"].get(family, -1)
        maps["species_to_level0"][sp_idx] = mappings["level0"].get(level0, -1)
    return maps


def move_row_keys(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return [{k: row[k] for k in CSV_LEVELS} for row in rows]
