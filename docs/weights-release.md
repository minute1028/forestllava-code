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

The `checkpoints/` names identify the stage and component. The LoRA directory and its two filenames follow the PEFT loading convention. The optional SAR warm-start baseline belongs to Stage 1 and is not a separate modality.

## Download and use

Run from the code repository root:

```bash
git lfs install
git clone https://huggingface.co/minute1028/forestllava-codeweights ../forestllava-codeweights
mv ../forestllava-codeweights/checkpoints ./checkpoints
```

Clone the weight repository into a separate directory; Git cannot clone it into a non-empty code checkout root. If direct Hugging Face access is slow or unavailable, set `HF_ENDPOINT=https://hf-mirror.com` for Hub downloads or use an accessible mirror. Upstream pretrained backbones and language models are not included. Stage 1 training requires DINOv3 and DeCUR; the mainline Stage 2 and Stage 3 constructors initialize the visual encoders from the released Stage-1 checkpoints without loading those two upstream files again. Obtain all required upstream assets from their original providers as described in [`pretrained-assets.md`](pretrained-assets.md) and place them under `artifacts/pretrained/` or `artifacts/adapters/`.

The downloaded `checkpoints/` directory is the default root used by the Stage-1–Stage-4 configurations and Python constructors. New training runs write under `outputs/checkpoints/`. If assets are stored elsewhere, pass the corresponding checkpoint arguments or edit the relevant YAML value. The optional GGT-MSI teacher checkpoint is not included. The LoRA adapter's `adapter_config.json` uses `Intel/neural-chat-7b-v3-3` as `base_model_name_or_path`; override it when loading with a local NeuralChat snapshot.

## Manifest fields

For each weight file, `manifest.json` records a stable ID, stage, component, repository-relative path, exact byte size, SHA-256 checksum, checkpoint format, corresponding configuration, file dependencies, required base models, upstream sources, and redistribution note. The manifest uses `forestllava-weights-2` paths relative to the weight repository root. The model cards describe the supported task, expected data layout, and code repository.
