# Local assets

This directory is for pretrained backbones, model checkpoints, adapters, exported features, and caches used by the training scripts. Asset files are not part of this repository.

The code and YAML defaults use paths relative to the repository root. Place local assets under the following directories, or pass the corresponding paths through command-line arguments and configuration files:

```text
artifacts/
  pretrained/    Upstream pretrained backbones and text models
  checkpoints/   Stage 1–4 checkpoints and baseline checkpoints
  adapters/      LoRA or other adapter weights
  exports/       Stage 3 semantic feature exports (train_semantic.pt, val_semantic.pt, test_semantic.pt)
  caches/        Stage 3 Geo caches consumed by Geo calibration and Stage 4
```

The full asset list, expected paths, upstream sources, and licensing notes are in [`docs/pretrained-assets.md`](../docs/pretrained-assets.md). The four-stage command sequence and cache generation are in [`docs/reproducibility.md`](../docs/reproducibility.md).

Trained model weights are planned for a separate Hugging Face model repository. Its link and download instructions will be added after that repository is created. See [`docs/weights-release.md`](../docs/weights-release.md) for the proposed file layout and release metadata.
