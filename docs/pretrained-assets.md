# Pretrained and external assets

Datasets, pretrained backbones, and external model weights are not included. The training code resolves upstream assets from relative paths under `artifacts/` (or from explicit command-line paths). The table below lists the assets referenced by the default code paths and configurations. The project-trained mainline checkpoints and LoRA adapter are released separately in [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights) and follow the stage-oriented `checkpoints/` layout documented in [`weights-release.md`](weights-release.md).

## Required and optional assets

| Asset | Expected default path | Used by | Upstream source | Redistribution note |
|---|---|---|---|---|
| DINOv3 ViT-L/16 SAT493M | `artifacts/pretrained/DINOv3/timm-vit_large_patch16_dinov3.sat493m/` | Stage 1 Optical training (`--optical_backbone dinov3_nir`) | Meta DINOv3 via timm model `vit_large_patch16_dinov3.sat493m` (https://github.com/facebookresearch/dinov3) | Not included. Follow the DINOv3 license and model card. The directory must contain the timm checkpoint files (for example `model.safetensors` and config). |
| RemoteCLIP ViT-L/14 | `artifacts/pretrained/RemoteCLIP/RemoteCLIP-ViT-L-14.pt` | Optical `remoteclip_nir` route and single-modal SemAlign code | RemoteCLIP release (https://github.com/LightDXY/RemoteCLIP) | Not included. Follow the upstream release terms. |
| GGTClip / GlobalGeoTree checkpoint | `artifacts/pretrained/GGTClip/GGT_6M.pth` | Semantic text context, MSI SemAlign components, and related Stage 3 modules | GlobalGeoTree (https://github.com/MUYang99/GlobalGeoTree) | Not included. Follow the upstream license and attribution requirements. |
| CLIP ViT-B/16 text model and tokenizer | `artifacts/pretrained/CLIP/clip-vit-base-patch16/` | MSI text space, SemAlign, and GGT text context | `openai/clip-vit-base-patch16` on Hugging Face (https://huggingface.co/openai/clip-vit-base-patch16) | Not included. Follow the model card and upstream license. A local Hugging Face snapshot directory is expected. |
| DeCUR RN50-MS checkpoint | `artifacts/pretrained/DeCUR/rn50_ssl4eo-s12_ms_decur_ep100.pth` | Stage 1 MSI auxiliary spatial branch | DeCUR / SSL4EO-S12 upstream release | Not included. Follow the upstream license for the pretrained checkpoint. |
| DeCUR RN50-SAR checkpoint (optional) | `artifacts/pretrained/DeCUR/rn50_ssl4eo-s12_sar_decur_ep100.pth` | Optional SAR experiments | DeCUR / SSL4EO-S12 upstream release | Optional; not used by the default SAR path. |
| ConvNeXt-Tiny ImageNet weights (optional) | `artifacts/pretrained/torchvision/convnext_tiny-983f1562.pth` | Optical `convnext_nir` ablation | TorchVision weights | Optional; follow PyTorch/TorchVision terms. |
| SAR EfficientNet-B0 warm-start checkpoint | `checkpoints/stage1/baselines/sar_warmstart.pth` | Default warm start in `forestllava.stage1_single_modal.training.sar.train` | Forest-LLaVA SAR baseline checkpoint, included in `minute1028/forestllava-codeweights` at `checkpoints/stage1/baselines/sar_warmstart.pth` | Optional. If it is not available, pass `--no_effb0_baseline_init` to initialize EfficientNet-B0 from ImageNet without this baseline checkpoint, or pass `--init_from_effb0_baseline` with another local path. |
| GGT-MSI teacher checkpoint (optional) | `outputs/checkpoints/stage3/semalign/ggt_msi_teacher/best_model.pth` | `forestllava.stage3_semalign_geo.semalign.train_single_modal --use_ggt_msi_teacher` | Project checkpoint trained with the GGT text context; optional and not included in the public weights repository | Optional; not used by the default pipeline. Train locally or pass a compatible checkpoint with `--ggt_msi_teacher_checkpoint`. |
| NeuralChat 7B language model | `artifacts/pretrained/NeuralChat/neural-chat-7b-v3-3/` | Stage 4 connector warm-up and instruction LoRA | `Intel/neural-chat-7b-v3-3` on Hugging Face | Not included. Follow the model card and license. A local Hugging Face snapshot is expected. |
| RS-LLaVA LoRA adapter | `artifacts/adapters/lora/RS-LLaVA/RS-llava-v1.5-7b-LoRA/` | Stage 4 initialization | RS-LLaVA project release | Not included. Follow the upstream license. |

DINOv3 and DeCUR are Stage-1 training assets. The mainline Stage 2 and Stage 3 constructors initialize the visual encoders from the released Stage-1 checkpoints and do not load either upstream checkpoint; Stage 3 single-modal training likewise initializes from the corresponding Stage-1 checkpoint. The legacy `--encoder_source pretrained` fusion ablation still loads upstream visual backbones by design. GGTClip and CLIP remain required by the semantic components listed above.

## Local directory layout

```text
artifacts/
  pretrained/
    DINOv3/timm-vit_large_patch16_dinov3.sat493m/
    RemoteCLIP/RemoteCLIP-ViT-L-14.pt
    GGTClip/GGT_6M.pth
    CLIP/clip-vit-base-patch16/
    DeCUR/
      rn50_ssl4eo-s12_ms_decur_ep100.pth
      rn50_ssl4eo-s12_sar_decur_ep100.pth   # optional
    torchvision/convnext_tiny-983f1562.pth  # optional
    NeuralChat/neural-chat-7b-v3-3/
  adapters/
    lora/RS-LLaVA/RS-llava-v1.5-7b-LoRA/
  exports/
    semalign/
  caches/
    forestllava_semalign_geo/
    forestllava_semantic_evidence/
```

The paths in `configs/` are relative to the repository root. If assets are stored elsewhere, pass the corresponding path arguments or update the YAML values. The repository's `.gitignore` excludes `artifacts/pretrained/`, `artifacts/adapters/`, `artifacts/exports/`, `artifacts/caches/`, `checkpoints/`, and training outputs. Released project weights occupy the separate top-level `checkpoints/` directory laid out in [`weights-release.md`](weights-release.md).

## Download and verification

Project-trained mainline checkpoints and the LoRA adapter are released in the Hugging Face model repository [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights). After downloading, copy its `checkpoints/` directory to this repository's root so that the released paths match the configuration defaults. The model repository's `manifest.json` records each file's stage, path, size, SHA-256 checksum, configuration, required base models, and upstream sources. Upstream pretrained files are not included there; obtain them from the providers listed in the table above.

The dataset is distributed separately via GitHub (https://github.com/minute1028/forestllava-dataset) and the Hugging Face Dataset repository (https://huggingface.co/datasets/minute1028/forestllava-dataset). The expected local layout is `data/forestllava_dataset/` with the split CSV files, optical/MSI/SAR TIFF folders, label JSON files, and `species_profiles_50.json`.
