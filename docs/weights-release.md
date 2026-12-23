# Model weight release layout

The GitHub repository stores code, configurations, and documentation. Model checkpoints and adapters are intended for a separate Hugging Face model repository. Preserve the relative directory layout expected by the YAML configuration files so the downloaded files can be placed under `artifacts/`.

## Suggested Hugging Face repository layout

```text
README.md                         Model card and download instructions
manifest.json                     File names, stages, sizes, checksums, and requirements
artifacts/
  pretrained/                     Only if redistribution terms allow it
  checkpoints/
    baselines/sar_50species/       Optional SAR warm-start baseline
    forestclip_optical/seed42/     Stage 1 Optical checkpoint
    forestclip_msi/seed42/         Stage 1 MSI checkpoint
    forestclip_sar/seed42/         Stage 1 SAR checkpoint
    forestclip_fusion/seed42/      Stage 2 ForestFusion checkpoint
    forestclip_semclip/seed42/     Stage 3 single-modal / fused SemAlign checkpoints
    forestclip_geo/seed42/         Stage 3 Geo calibration checkpoint
    forestllava_llm/               Stage 4 connector and instruction-tuned weights
  adapters/                        Released LoRA or other adapter weights
  caches/                          Optional precomputed Stage 3 semantic/Geo caches
```

Only upload files intended for public distribution. Pretrained files belonging to other projects should be included only when their terms explicitly allow redistribution. Otherwise, document the source and let users obtain them from the original provider.

## Recommended manifest fields

For each weight file, record the stage, model component, file name, size, SHA-256 checksum, checkpoint format, corresponding configuration, required base model, upstream source, and applicable license terms. The model card should also describe the supported task, expected data layout, and the code revision used to produce the file.

After the Hugging Face repository is created, replace the placeholder instructions with its actual repository ID and add a matching download command. Keep the code repository's Git history free of large weight files.
