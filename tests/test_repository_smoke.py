"""CPU-friendly import checks for the public training entry points."""

import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from unittest.mock import patch

import numpy as np
import rasterio
import yaml
from rasterio.transform import from_origin

from forestllava.common.data import forest_fusion_dataset


ENTRY_POINTS = (
    "forestllava.stage1_single_modal.training.optical.train",
    "forestllava.stage1_single_modal.training.msi.train",
    "forestllava.stage1_single_modal.training.sar.train",
    "forestllava.stage2_fusion.training.train_classification",
    "forestllava.stage3_semalign_geo.semalign.train_single_modal",
    "forestllava.stage3_semalign_geo.semalign.train_fused",
    "forestllava.stage3_semalign_geo.geo.train",
    "forestllava.stage4_language.training.train_connector_warmup",
    "forestllava.stage4_language.training.train_instruction_lora",
    "forestllava.stage3_semalign_geo.tools.build_semantic_geo_cache",
    "forestllava.stage4_language.tools.build_semantic_cache",
    "forestllava.stage4_language.evaluation.generate_predictions",
    "forestllava.stage4_language.evaluation.eval_forestllava",
    "third_party.geotreeclip.model_loading",
)


class RepositorySmokeTest(unittest.TestCase):
    def test_training_entry_points_import(self):
        for module_name in ENTRY_POINTS:
            with self.subTest(module=module_name):
                self.assertIsNotNone(import_module(module_name))

    def test_stage_configurations_parse(self):
        config_dir = Path(__file__).resolve().parents[1] / "configs"
        config_files = sorted(config_dir.glob("stage*/*.yaml"))
        self.assertTrue(config_files)
        for config_path in config_files:
            with self.subTest(config=config_path.name):
                self.assertIsInstance(
                    yaml.safe_load(config_path.read_text(encoding="utf-8")), dict
                )

    def test_forest_fusion_dataset_cpu_sample(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            labels = root / "labels"
            labels.mkdir()
            sample_id = "sample-1"

            image_paths = {}
            for name, count, height, width in (
                ("optical", 4, 100, 100),
                ("msi", 12, 6, 6),
                ("sar", 2, 6, 6),
            ):
                image_path = root / f"{sample_id}_{name}.tif"
                data = np.ones((count, height, width), dtype=np.float32)
                with rasterio.open(
                    image_path,
                    "w",
                    driver="GTiff",
                    height=height,
                    width=width,
                    count=count,
                    dtype="float32",
                    transform=from_origin(0, height, 1, 1),
                ) as dataset:
                    dataset.write(data)
                image_paths[name] = {sample_id: str(image_path)}

            csv_path = root / "samples.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "sample_id", "is_valid", "level0", "level1_family",
                        "level2_genus", "level3_species",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "sample_id": sample_id,
                    "is_valid": "true",
                    "level0": "tree",
                    "level1_family": "family",
                    "level2_genus": "genus",
                    "level3_species": "species",
                })
            (labels / f"{sample_id}.text.json").write_text("{}", encoding="utf-8")
            (labels / f"{sample_id}.auxiliary.json").write_text(
                json.dumps({"longitude": -100.0, "latitude": 40.0}),
                encoding="utf-8",
            )

            with patch.object(
                forest_fusion_dataset, "DEFAULT_LABEL_ROOT", str(labels)
            ):
                dataset = forest_fusion_dataset.ForestFusionDataset(
                    str(csv_path),
                    opt_ix=image_paths["optical"],
                    msi_ix=image_paths["msi"],
                    sar_ix=image_paths["sar"],
                )
                item = dataset[0]

            self.assertEqual(tuple(item["optical"].shape), (4, 100, 100))
            self.assertEqual(tuple(item["msi"].shape), (1, 12, 6, 6))
            self.assertEqual(tuple(item["sar"].shape), (1, 2, 6, 6))
            self.assertEqual(tuple(item["geo"].shape), (27,))
            self.assertTrue(bool(item["modality_mask"].all()))

    def test_semantic_cache_builder_reads_species_profiles(self):
        from forestllava.stage4_language.tools.build_semantic_cache import _load_species_taxonomy

        with TemporaryDirectory() as temp_dir:
            profile_path = Path(temp_dir) / "species_profiles_50.json"
            profile_path.write_text(
                json.dumps({
                    "Example species": {
                        "genus": "Exampleg",
                        "family": "Examplef",
                        "life_form": "tree",
                        "common_name": "Example",
                    }
                }),
                encoding="utf-8",
            )
            taxonomy = _load_species_taxonomy(str(profile_path), ["Example species"])
            self.assertEqual(taxonomy["Example species"]["genus"], "Exampleg")
            self.assertEqual(taxonomy["Example species"]["family"], "Examplef")
            self.assertEqual(taxonomy["Example species"]["life_form"], "tree")
            self.assertEqual(_load_species_taxonomy("", ["Example species"]), {})


if __name__ == "__main__":
    unittest.main()
