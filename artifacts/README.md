# Local assets

This directory is for upstream pretrained backbones and initialization adapters, plus intermediate features and caches created while running the training scripts. Released Forest-LLaVA checkpoints live separately under `checkpoints/` at the repository root. Asset files are not part of Git.

The code and YAML defaults use paths relative to the repository root. Place local assets under the following directories, or pass the corresponding paths through command-line arguments and configuration files:

```text
artifacts/
  pretrained/    Upstream pretrained backbones and text models
  adapters/      Upstream initialization adapters (for example, RS-LLaVA)
  exports/       Stage 3 semantic feature exports (train_semantic.pt, val_semantic.pt, test_semantic.pt)
  caches/        Stage 3 Geo caches and Stage 4 semantic evidence caches
```

The full asset list, expected paths, upstream sources, and licensing notes are in [`docs/pretrained-assets.md`](../docs/pretrained-assets.md). The four-stage command sequence and cache generation are in [`docs/reproducibility.md`](../docs/reproducibility.md).

Released mainline model weights and the LoRA adapter are available in the Hugging Face model repository [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights). Copy its `checkpoints/` directory to the code repository root. See [`docs/weights-release.md`](../docs/weights-release.md) for the layout, download command, and manifest fields.
