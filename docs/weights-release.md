# Model weight release layout

The GitHub repository stores code, configurations, and documentation. Released mainline checkpoints and adapters are hosted in the Hugging Face model repository [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights). Preserve the relative directory layout expected by the YAML configuration files so the downloaded files can be placed under `artifacts/`.

## Hugging Face repository layout

```text
README.md                         Model card and download instructions
README.zh-CN.md                   Chinese model card
manifest.json                     File names, stages, sizes, checksums, and requirements
artifacts/
  checkpoints/
    baselines/sar_50species/      Optional SAR warm-start baseline
    forestclip_optical/seed{42,369,1028}/  Stage 1 Optical checkpoints (three seeds)
    forestclip_msi/seed{42,369,1028}/      Stage 1 MSI checkpoints (three seeds)
    forestclip_sar/seed{42,369,1028}/      Stage 1 SAR checkpoints (three seeds)
    forestclip_fusion/seed{42,369,1028}/   Stage 2 ForestFusion checkpoints (three seeds)
    forestclip_semclip/seed{42,369,1028}/  Stage 3 single-modal and fused SemAlign checkpoints (three seeds)
    forestclip_geo/seed{42,369,1028}/      Stage 3 Geo calibration checkpoints (three seeds)
    forestllava_llm/                       Stage 4 connector and instruction-tuned adapter
```

Directory names follow the canonical paths expected by the YAML configurations and Python defaults. Stage 1, Stage 2, and Stage 3 include seeds 42, 369, and 1028; Stage 4 checkpoints are single-seed releases and are not annotated by seed number in the model card.

Download the repository and copy its `artifacts/checkpoints/` directory under `artifacts/` in this code repository:

```bash
git lfs install
git xet install
git clone https://huggingface.co/minute1028/forestllava-codeweights ../forestllava-codeweights
mkdir -p artifacts
cp -r ../forestllava-codeweights/artifacts/checkpoints artifacts/
```

If direct Hugging Face access is slow or unavailable, use `HF_ENDPOINT=https://hf-mirror.com` with `huggingface-cli download` or clone from a mirror. The released weights cover the US-50 mainline. Stage 1, Stage 2, and Stage 3 include three seeds (42, 369, and 1028); Stage 4 checkpoints are single-seed releases and are not annotated by seed number. Upstream pretrained backbones and language models are not included; follow [`pretrained-assets.md`](pretrained-assets.md) to obtain them from their original providers. The optional GGT-MSI teacher checkpoint is not included in the public repository. The LoRA adapter's `adapter_config.json` uses `Intel/neural-chat-7b-v3-3` as `base_model_name_or_path`; override it when loading with a local NeuralChat snapshot.

## Manifest fields

For each weight file, `manifest.json` records the stage, model component, seed where applicable (Stage 1, Stage 2, and Stage 3 three-seed checkpoints), repository-relative path, exact byte size, SHA-256 checksum, checkpoint format, corresponding configuration, required base models, upstream sources, and redistribution note. The model card describes the supported task, expected data layout, and code repository. Keep the code repository's Git history free of large weight files.
