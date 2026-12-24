# Model weight release layout

The GitHub repository stores code, configurations, and documentation. Released mainline checkpoints and adapters are hosted separately in the Hugging Face model repository [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights). The repository uses one stage-oriented layout:

```text
README.md
README.zh-CN.md
manifest.json
checkpoints/
  stage1/
    optical.pth
    msi.pth
    sar.pth
    baselines/sar_warmstart.pth       optional SAR warm-start baseline
  stage2/
    forestfusion.pth
  stage3/
    semalign/
      optical.pth
      msi.pth
      sar.pth
      fused.pth
    geo/
      calibration.pth
  stage4/
    connector_warmup.pth
    instruction_lora/
      connector.pth
      lora_adapter/
        adapter_config.json
        adapter_model.safetensors
```

The `checkpoints/` names identify the stage and component. The LoRA directory and its two filenames follow the PEFT loading convention. Public paths do not encode input-modality combinations or training-run metadata. The optional SAR warm-start baseline belongs to Stage 1 and is not a separate modality.

## Download and use

Run from the code repository root:

```bash
git lfs install
git clone https://huggingface.co/minute1028/forestllava-codeweights ../forestllava-codeweights
mv ../forestllava-codeweights/checkpoints ./checkpoints
```

Clone the weight repository into a separate directory; Git cannot clone it into a non-empty code checkout root. If direct Hugging Face access is slow or unavailable, set `HF_ENDPOINT=https://hf-mirror.com` for Hub downloads or use an accessible mirror. Upstream pretrained backbones and language models are not included. Obtain them from their original providers as described in [`pretrained-assets.md`](pretrained-assets.md) and place them under `artifacts/pretrained/` or `artifacts/adapters/`.

The downloaded `checkpoints/` directory is the default root used by the Stage-1–Stage-4 configurations and Python constructors. New training runs write under `outputs/checkpoints/`; they do not overwrite the released files. If assets are stored elsewhere, pass the corresponding checkpoint arguments or edit the relevant YAML value. The optional GGT-MSI teacher checkpoint is not included in the public repository. The LoRA adapter's `adapter_config.json` uses `Intel/neural-chat-7b-v3-3` as `base_model_name_or_path`; override it when loading with a local NeuralChat snapshot.

## Manifest fields

For each weight file, `manifest.json` records a stable ID, stage, component, repository-relative path, exact byte size, SHA-256 checksum, checkpoint format, corresponding configuration, file dependencies, required base models, upstream sources, and redistribution note. The manifest uses `forestllava-weights-2` paths relative to the weight repository root. The model cards describe the supported task, expected data layout, and code repository. The code repository's Git history does not contain large weight files.

The previous release snapshot remains available through the `v1.0.0` tag for provenance. The current `main` branch is the canonical stage-oriented layout.
