import csv
import json
import logging
import os
import warnings
from collections import Counter
from typing import Dict, List, Optional, Tuple

# Route rasterio/GDAL TIFF-header warnings through logging instead of the warnings module.
logging.getLogger('rasterio').setLevel(logging.ERROR)
logging.getLogger('rasterio._env').setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import rasterio
import torch
from torch.utils.data import DataLoader, Dataset


DEFAULT_IMAGE_ROOT = "data/forestllava_dataset/遥感影像"
DEFAULT_LABEL_ROOT = "data/forestllava_dataset/标签"
DEFAULT_SPLIT_TO_CSV = {
    "训练集": "data/forestllava_dataset/验证子数据集/validation_train_50species.csv",
    "验证集": "data/forestllava_dataset/验证子数据集/validation_val_50species.csv",
    "测试集": "data/forestllava_dataset/验证子数据集/validation_test_50species.csv",
}
DEFAULT_AUX_FIELDS = [
    "longitude",
    "latitude",
    "elevation",
    "slope",
    "aspect",
    "soil_moisture_0_5cm",
    "soil_moisture_5_15cm",
    "soil_moisture_15_30cm",
] + [f"bio{i:02d}" for i in range(1, 20)]
TEXT_FIELDS = ["level0", "level1_family", "level2_genus", "level3_species"]


def _read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, list):
        if not data:
            raise ValueError(f"JSON file is empty list: {path}")
        return data[0]
    if not isinstance(data, dict):
        raise ValueError(f"Unsupported JSON payload in {path}: {type(data)}")
    return data


def _safe_float(value):
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class ForestTifDataset(Dataset):
    """Read forest TIFF samples from a CSV index while preserving the model input contract."""

    def __init__(
        self,
        modality: str = "多光谱",
        split: str = "测试集",
        csv_path: Optional[str] = None,
        image_root: str = DEFAULT_IMAGE_ROOT,
        label_root: str = DEFAULT_LABEL_ROOT,
        max_samples: Optional[int] = None,
        skip_invalid: bool = True,
        image_index: Optional[Dict[str, str]] = None,
    ):
        if modality != "多光谱":
            raise ValueError(f"ForestTifDataset currently only supports 多光谱, got {modality}")

        self.modality = modality
        self.split = split
        self.csv_path = csv_path or DEFAULT_SPLIT_TO_CSV[split]
        self.image_root = image_root
        self.label_root = label_root
        self.max_samples = max_samples
        self.skip_invalid = skip_invalid
        self.aux_fields = DEFAULT_AUX_FIELDS

        self.image_dir = os.path.join(self.image_root, self.modality)
        # If split subdirectory exists, use it; otherwise all tifs are flat
        split_dir = os.path.join(self.image_dir, self.split)
        if os.path.isdir(split_dir) and os.listdir(split_dir):
            self.image_dir = split_dir
        self.skip_reason_counter: Counter = Counter()
        self.skipped_samples: List[Dict[str, str]] = []
        self.total_csv_rows = 0
        self.valid_csv_rows = 0
        self.image_index = image_index if image_index is not None else self._build_image_index()
        self.samples = self._build_samples()

    def _build_image_index(self) -> Dict[str, str]:
        """Build the sample_id-to-image-path index in one directory scan."""
        index: Dict[str, str] = {}
        if not os.path.isdir(self.image_dir):
            return index

        for root, _, files in os.walk(self.image_dir):
            for name in files:
                if not name.lower().endswith(".tif"):
                    continue
                sample_id = name.split("_", 1)[0].strip()
                if sample_id and sample_id not in index:
                    index[sample_id] = os.path.join(root, name)
        return index

    def _build_samples(self) -> List[Dict]:
        samples: List[Dict] = []
        with open(self.csv_path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                self.total_csv_rows += 1
                sample_id = str(row["sample_id"]).strip()
                if not sample_id:
                    self._record_skip("missing_sample_id", sample_id or "UNKNOWN")
                    continue

                if self.skip_invalid and str(row.get("is_valid", "")).strip().lower() != "true":
                    self._record_skip("invalid_csv_flag", sample_id)
                    continue
                self.valid_csv_rows += 1

                image_path = self._find_image_path(sample_id)
                if image_path is None:
                    self._record_skip("missing_image", sample_id)
                    continue

                text_path = os.path.join(self.label_root, f"{sample_id}.text.json")
                if not os.path.exists(text_path):
                    self._record_skip("missing_text_json", sample_id)
                    continue

                aux_path = os.path.join(self.label_root, f"{sample_id}.auxiliary.json")
                if not os.path.exists(aux_path):
                    self._record_skip("missing_auxiliary_json", sample_id)
                    continue

                samples.append(
                    {
                        "sample_id": sample_id,
                        "csv_row": row,
                        "image_path": image_path,
                        "text_path": text_path,
                        "aux_path": aux_path,
                    }
                )
                if self.max_samples is not None and len(samples) >= self.max_samples:
                    break
        return samples

    def _record_skip(self, reason: str, sample_id: str):
        self.skip_reason_counter[reason] += 1
        self.skipped_samples.append({"sample_id": sample_id, "reason": reason})

    def _find_image_path(self, sample_id: str) -> Optional[str]:
        return self.image_index.get(sample_id)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict:
        sample = self.samples[index]

        with rasterio.open(sample["image_path"]) as src:
            image = src.read().astype("float32")
        image_tensor = torch.from_numpy(image).unsqueeze(0)
        image_mask = torch.ones(1, dtype=torch.bool)

        text_json = _read_json(sample["text_path"])
        csv_row = sample["csv_row"]
        text_data = {
            field: str(text_json.get(field, csv_row.get(field, ""))).strip()
            for field in TEXT_FIELDS
        }

        auxiliary_json = _read_json(sample["aux_path"]).copy()
        aux_mask_list: List[bool] = []
        for field in self.aux_fields:
            value = auxiliary_json.get(field)
            if value is None:
                if field in ("longitude", "latitude"):
                    csv_value = _safe_float(csv_row.get(field))
                    if csv_value is None:
                        raise KeyError(f"Critical field {field} missing for sample {sample['sample_id']}")
                    auxiliary_json[field] = csv_value
                    aux_mask_list.append(True)
                else:
                    auxiliary_json[field] = 0.0
                    aux_mask_list.append(False)
            else:
                aux_mask_list.append(True)
        aux_mask = torch.tensor(aux_mask_list, dtype=torch.bool)

        return {
            "sample_id": sample["sample_id"],
            "images": image_tensor,
            "text_data": text_data,
            "auxiliary_data": auxiliary_json,
            "image_mask": image_mask,
            "aux_mask": aux_mask,
        }

    @property
    def summary(self) -> Dict:
        return {
            "csv_path": self.csv_path,
            "image_dir": self.image_dir,
            "label_root": self.label_root,
            "total_csv_rows": self.total_csv_rows,
            "valid_csv_rows": self.valid_csv_rows,
            "loaded_samples": len(self.samples),
            "skipped_samples": len(self.skipped_samples),
            "skip_reasons": dict(self.skip_reason_counter),
            "skipped_sample_preview": self.skipped_samples[:20],
        }

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Tuple[torch.Tensor, List[Dict], List[Dict], torch.Tensor, torch.Tensor]:
        images = torch.stack([item["images"] for item in batch], dim=0)
        text_data = [item["text_data"] for item in batch]
        auxiliary_data = [item["auxiliary_data"] for item in batch]
        image_mask = torch.stack([item["image_mask"] for item in batch], dim=0)
        aux_mask = torch.stack([item["aux_mask"] for item in batch], dim=0)
        return images, text_data, auxiliary_data, image_mask, aux_mask

    def create_dataloader(self, batch_size: int = 32, num_workers: int = 0, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=self.collate_fn,
        )
