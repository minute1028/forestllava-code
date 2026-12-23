# Local assets

This directory is for pretrained backbones, model checkpoints, adapters, exported features, and caches used by the training scripts. Asset files are not part of this repository.

The code and YAML defaults use paths relative to the repository root. Place local assets under the following directories, or pass the corresponding paths through command-line arguments and configuration files:

```text
artifacts/
  pretrained/    Upstream pretrained backbones and text models
  checkpoints/   Stage 1–4 checkpoints and baseline checkpoints
  adapters/      LoRA or other adapter weights
  exports/       Stage 3 semantic feature exports (train_semantic.pt, val_semantic.pt, test_semantic.pt)
  caches/        Stage 3 Geo caches (forestllava_semalign_geo/) and Stage 4 semantic evidence caches (forestllava_semantic_evidence/)
```

The full asset list, expected paths, upstream sources, and licensing notes are in [`docs/pretrained-assets.md`](../docs/pretrained-assets.md). The four-stage command sequence and cache generation are in [`docs/reproducibility.md`](../docs/reproducibility.md).

Released mainline model weights and the LoRA adapter are available in the Hugging Face model repository [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights). Copy its `artifacts/checkpoints/` directory under the code repository's `artifacts/` directory. See [`docs/weights-release.md`](../docs/weights-release.md) for the layout, download command, and manifest fields.
