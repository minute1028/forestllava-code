"""Regression tests for data handling, the maintained public scope, and metadata."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import forestllava
from forestllava.common.data.forest_fusion_dataset import ForestFusionDataset


class ForestFusionDatasetTest(unittest.TestCase):
    def _make_records(self, root, sample_ids):
        csv_path = root / "samples.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["sample_id", "is_valid", "level3_species"]
            )
            writer.writeheader()
            for sample_id in sample_ids:
                writer.writerow(
                    {
                        "sample_id": sample_id,
                        "is_valid": "true",
                        "level3_species": "Example species",
                    }
                )
        return csv_path

    def _write_labels(self, directory, sample_ids, longitude=0.0):
        directory.mkdir()
        for sample_id in sample_ids:
            (directory / f"{sample_id}.text.json").write_text("{}", encoding="utf-8")
            (directory / f"{sample_id}.auxiliary.json").write_text(
                json.dumps({"longitude": longitude, "latitude": 40.0}),
                encoding="utf-8",
            )

    def test_disabled_modalities_do_not_mask_missing_enabled_modalities(self):
        modalities = {
            "full": "oms",
            "o": "o",
            "m": "m",
            "s": "s",
            "om": "om",
            "os": "os",
            "ms": "ms",
        }
        cases = [
            ({}, {"full"}),
            ({"disable_optical": True}, {"full", "ms"}),
            ({"disable_msi": True}, {"full", "os"}),
            ({"disable_sar": True}, {"full", "om"}),
            ({"disable_optical": True, "disable_msi": True}, {"full", "s", "os", "ms"}),
            ({"disable_optical": True, "disable_sar": True}, {"full", "m", "om", "ms"}),
            ({"disable_msi": True, "disable_sar": True}, {"full", "o", "om", "os"}),
        ]
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            csv_path = self._make_records(root, list(modalities))
            labels = root / "labels"
            self._write_labels(labels, list(modalities))
            for disabled, expected in cases:
                with self.subTest(disabled=disabled):
                    indices = {
                        key: {
                            sample_id: str(root / f"{sample_id}_{key}.tif")
                            for sample_id, available in modalities.items()
                            if letter in available
                        }
                        for key, letter in zip(("opt", "msi", "sar"), "oms")
                    }
                    dataset = ForestFusionDataset(
                        str(csv_path),
                        opt_ix=indices["opt"],
                        msi_ix=indices["msi"],
                        sar_ix=indices["sar"],
                        label_root=str(labels),
                        **disabled,
                    )
                    self.assertEqual(
                        {item["sample_id"] for item in dataset.samples}, expected
                    )

    def test_explicit_label_root_is_isolated_from_module_global(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            csv_path = self._make_records(root, ["sample-1"])
            labels_a = root / "labels-a"
            labels_b = root / "labels-b"
            self._write_labels(labels_a, ["sample-1"], longitude=-100.0)
            self._write_labels(labels_b, ["sample-1"], longitude=-80.0)
            # Module-global path points nowhere; each instance must use its own root.
            with patch(
                "forestllava.common.data.forest_fusion_dataset.DEFAULT_LABEL_ROOT",
                str(root / "unused-global-labels"),
            ):
                kwargs = {
                    "csv_path": str(csv_path),
                    "opt_ix": {"sample-1": "unused"},
                    "msi_ix": {"sample-1": "unused"},
                    "sar_ix": {"sample-1": "unused"},
                }
                dataset_a = ForestFusionDataset(label_root=str(labels_a), **kwargs)
                dataset_b = ForestFusionDataset(label_root=str(labels_b), **kwargs)

            self.assertEqual(len(dataset_a), 1)
            self.assertEqual(len(dataset_b), 1)
            geo_a, mask_a = dataset_a._load_geo("sample-1")
            geo_b, _ = dataset_b._load_geo("sample-1")
            self.assertEqual(float(geo_a[0]), -100.0)
            self.assertEqual(float(geo_b[0]), -80.0)
            self.assertEqual(float(mask_a.sum()), 2.0)

    def test_label_root_defaults_to_module_global_for_compatibility(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            csv_path = self._make_records(root, ["sample-1"])
            labels = root / "labels"
            self._write_labels(labels, ["sample-1"], longitude=-70.0)
            with patch(
                "forestllava.common.data.forest_fusion_dataset.DEFAULT_LABEL_ROOT",
                str(labels),
            ):
                dataset = ForestFusionDataset(
                    str(csv_path),
                    opt_ix={"sample-1": "unused"},
                    msi_ix={"sample-1": "unused"},
                    sar_ix={"sample-1": "unused"},
                )
            self.assertEqual(len(dataset), 1)
            self.assertEqual(float(dataset._load_geo("sample-1")[0][0]), -70.0)


class ConfigurationTest(unittest.TestCase):
    def test_unknown_visual_fusion_override_is_rejected(self):
        from forestllava.stage2_fusion.model.visual_fusion.visual_fusion import (
            VisualFusion,
        )

        with self.assertRaisesRegex(TypeError, "typo_option"):
            VisualFusion(
                output_dim=32,
                fusion_dim=32,
                native_dim_optical=32,
                native_dim_msi=16,
                native_dim_sar=24,
                typo_option=8,
            )

    def test_explicit_cli_value_equal_to_default_survives_yaml(self):
        from forestllava.stage2_fusion.training.train_fusion import (
            apply_config_defaults,
        )

        parser = argparse.ArgumentParser()
        parser.add_argument("--config", default=None)
        parser.add_argument("--epochs", type=int, default=12)
        parser.add_argument("--lr", type=float, default=8e-5)
        parser.add_argument("--seed", type=int, default=42)
        argv = [
            "train_fusion.py",
            "--config=run.yaml",
            "--epochs=12",
            "--lr",
            "0.001",
        ]
        args = parser.parse_args(argv[1:])
        cfg = {"training": {"epochs": 99, "lr": 0.5, "seed": 7}}
        with patch.object(sys, "argv", argv):
            result = apply_config_defaults(args, cfg, parser)
        self.assertEqual(result.epochs, 12)
        self.assertEqual(result.lr, 0.001)
        self.assertEqual(result.seed, 7)


class PackageMetadataTest(unittest.TestCase):
    def test_public_package_version_matches_pyproject(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        text = pyproject.read_text(encoding="utf-8")
        self.assertIn(f'version = "{forestllava.__version__}"', text)


class RepositoryScopeTest(unittest.TestCase):
    def test_removed_legacy_modules_are_not_importable(self):
        legacy_modules = (
            "forestllava.stage2_fusion.model.fusion.ocmrf",
            "forestllava.stage2_fusion.model.fusion.ocmrf_score_guided",
            "forestllava.stage2_fusion.model.fusion.primitives",
            "forestllava.stage2_fusion.model.fusion.score_evidence",
            "forestllava.stage2_fusion.model.fusion.shared_context",
            "forestllava.stage2_fusion.model.fusion.shared_fusion",
            "forestllava.stage2_fusion.training.train_score_evidence",
        )
        for module_name in legacy_modules:
            with self.subTest(module=module_name):
                self.assertIsNone(importlib.util.find_spec(module_name))

    def test_retained_score_prior_respects_availability(self):
        import torch

        from forestllava.stage2_fusion.model.fusion.evidence_prior import (
            score_prior_from_logits,
        )

        logits = {
            modality: torch.randn(4, 7)
            for modality in ("optical", "msi", "sar")
        }
        mask = torch.tensor(
            [[1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.float
        )
        prior = score_prior_from_logits(logits, modality_mask=mask)
        self.assertEqual(tuple(prior.shape), (4, 3))
        self.assertTrue(bool(torch.isfinite(prior).all()))
        torch.testing.assert_close(prior.sum(dim=-1)[:3], torch.ones(3))
        self.assertEqual(prior[-1].abs().sum().item(), 0.0)

    def test_removed_training_paths_fail_with_guidance(self):
        from forestllava.stage2_fusion.training import classification_core
        from forestllava.stage2_fusion.training import train_fusion

        with self.assertRaisesRegex(RuntimeError, "train_classification"):
            classification_core.build_visual_model(None, None)
        with self.assertRaisesRegex(RuntimeError, "Stage-3"):
            train_fusion.build_score_logit_lookups()


if __name__ == "__main__":
    unittest.main()
