# Four-stage reproducibility guide

Run all commands from the repository root after creating the environment described in [`dependencies.md`](dependencies.md). Asset locations and upstream sources are listed in [`pretrained-assets.md`](pretrained-assets.md). Relative paths below are the defaults used by the code and YAML configurations.

## 0. Environment and data layout

```bash
conda env create -f environment.yml
conda activate forestllava

export DATA_ROOT=data/forestllava_dataset
export TRAIN_CSV="$DATA_ROOT/验证子数据集/validation_train_50species.csv"
export VAL_CSV="$DATA_ROOT/验证子数据集/validation_val_50species.csv"
export TEST_CSV="$DATA_ROOT/验证子数据集/validation_test_50species.csv"
```

The dataset repository must be downloaded or linked to `data/forestllava_dataset/` with the structure described in [`../artifacts/README.md`](../artifacts/README.md). The dataset is distributed via GitHub (https://github.com/minute1028/forestllava-dataset) and the Hugging Face Dataset repository (https://huggingface.co/datasets/minute1028/forestllava-dataset). The released mainline checkpoints and LoRA adapter for the US-50 benchmark (Stage 1 and Stage 2 include seeds 42, 369, and 1028; Stage 3 and Stage 4 are single-seed releases) are available from [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights); download that repository and copy its `artifacts/checkpoints/` directory under `artifacts/` to populate the canonical paths used below. Place the required upstream pretrained assets under `artifacts/pretrained/` and `artifacts/adapters/`, or pass explicit path arguments to each command.

## 1. Stage 1 — modality-specific encoders

### Optical

```bash
python -m forest_clip.train.optical.train_optical_adapter_v7 \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --image_dir "$DATA_ROOT/遥感影像/光学" \
  --optical_backbone dinov3_nir \
  --dinov3_model_name vit_large_patch16_dinov3.sat493m \
  --dinov3_checkpoint artifacts/pretrained/DINOv3/timm-vit_large_patch16_dinov3.sat493m \
  --ggt_checkpoint artifacts/pretrained/GGTClip/GGT_6M.pth \
  --clip_model artifacts/pretrained/CLIP/clip-vit-base-patch16 \
  --ckpt_root artifacts/checkpoints/forestclip_optical/dinov3_nirv2_50species \
  --exp_root outputs/experiments/forestclip_optical/dinov3_nirv2_50species \
  --seed 42 \
  --epochs 60
```

The legacy `remoteclip_nir` route can be selected with `--optical_backbone remoteclip_nir --checkpoint artifacts/pretrained/RemoteCLIP/RemoteCLIP-ViT-L-14.pt`.

### MSI

```bash
python -m forest_clip.train.msi.train_msi_spectral_v7 \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --image_root "$DATA_ROOT/遥感影像" \
  --label_root "$DATA_ROOT/标签" \
  --decur_checkpoint_path artifacts/pretrained/DeCUR/rn50_ssl4eo-s12_ms_decur_ep100.pth \
  --checkpoint_path artifacts/pretrained/GGTClip/GGT_6M.pth \
  --clip_model_name artifacts/pretrained/CLIP/clip-vit-base-patch16 \
  --checkpoint_root artifacts/checkpoints/forestclip_msi/spectralsetv7_50species \
  --experiment_root outputs/experiments/forestclip_msi/spectralsetv7_50species \
  --seed 42
```

### SAR

```bash
python -m forest_clip.train.sar.train_sar_v7 \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --image_dir "$DATA_ROOT/遥感影像/SAR" \
  --ckpt_root artifacts/checkpoints/forestclip_sar/sar_v7_50species \
  --exp_root outputs/experiments/forestclip_sar/sar_v7_50species \
  --seed 42
```

The default SAR command warm-starts from `artifacts/checkpoints/baselines/sar_50species/best_model.pth` when that file is present. If it is not, add `--no_effb0_baseline_init` to initialize EfficientNet-B0 from ImageNet without the baseline checkpoint, or pass another local path with `--init_from_effb0_baseline`.

The three Stage-1 runs save `best_model.pth` in their checkpoint roots. The published weights use canonical seed-specific locations such as `artifacts/checkpoints/forestclip_optical/seed42/best_model.pth`, `artifacts/checkpoints/forestclip_msi/seed42/best_model.pth`, and `artifacts/checkpoints/forestclip_sar/seed42/best_model.pth`. If local training writes timestamped subdirectories, copy or link the selected checkpoint to those paths, or pass the explicit paths to Stage 2 with `--optical_purecls_ckpt`, `--msi_purecls_ckpt`, and `--sar_purecls_ckpt`.

## 2. Stage 2 — ForestFusion classification

```bash
python -m forest_clip.train.visual_fusion.train_visual_fusion_v9d_cls \
  --config configs/stage2/forestfusion_classification.yaml \
  --optical_purecls_ckpt artifacts/checkpoints/forestclip_optical/dinov3_nirv2_50species/<optical_run>/best_model.pth \
  --msi_purecls_ckpt artifacts/checkpoints/forestclip_msi/spectralsetv7_50species/<msi_run>/best_model.pth \
  --sar_purecls_ckpt artifacts/checkpoints/forestclip_sar/sar_v7_50species/<sar_run>/best_model.pth \
  --seed 42
```

The YAML file defines the dataset paths, output directories, optimizer, missing-modality sampling, and ForestFusion settings. Replace `<optical_run>`, `<msi_run>`, and `<sar_run>` with the timestamped run directories created in Stage 1 (or with the paths in the released weight repository). The canonical Stage-2 checkpoint path used by the released configuration is `artifacts/checkpoints/forestclip_fusion/seed42/best_model.pth`; copy or link the selected `best_model.pth` there after training.

## 3. Stage 3 — semantic alignment and Geo calibration

### 3.1 Single-modal semantic alignment

The single-modal semantic projections are used by the Stage-3 fusion configuration's `seed_sources`. Run the command for each modality (`optical`, `msi`, `sar`):

```bash
python -m forest_clip.train.semclip.train_single_modal_semclip \
  --modality optical \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --image_root "$DATA_ROOT/遥感影像" \
  --label_root "$DATA_ROOT/标签" \
  --ckpt_root artifacts/checkpoints/forestclip_semclip/single_modal_50species \
  --exp_root outputs/experiments/forestclip_semclip/single_modal_50species \
  --seed 42
```

For the final optical route, also pass `--optical_backbone dinov3_nir` and `--image_encoder_init_checkpoint <Stage-1 optical checkpoint>`; for MSI and SAR, use `--modality msi` and `--modality sar` with their corresponding Stage-1 checkpoints. Use `--help` to see the modality-specific options and loss flags. The canonical paths expected by `configs/stage3/forestfusion_semalign.yaml` are `artifacts/checkpoints/forestclip_semclip/seed42/{optical,msi,sar}/best_model.pth`. Copy or link the selected single-modal checkpoints there, or override the corresponding `seed_sources` fields through CLI arguments.

### 3.2 Fused semantic alignment and feature export

```bash
python -m forest_clip.train.visual_fusion.train_visual_fusion_v9d_clip \
  --config configs/stage3/forestfusion_semalign.yaml \
  --seed 42 \
  --semantic_feature_export_dir artifacts/exports/semalign
```

The YAML file contains `seed_sources` for the Stage-2 and Stage-1 initialization checkpoints. If those files are not at the paths in the YAML, pass explicit `--visual_warmup_ckpt`, `--optical_purecls_ckpt`, `--msi_purecls_ckpt`, `--sar_purecls_ckpt`, and `--optical_semalign_projector_ckpt` values. The command exports no-Geo features as `train_semantic.pt`, `val_semantic.pt`, and `test_semantic.pt` under `artifacts/exports/semalign/`.

### 3.3 Build Geo caches

Join each semantic feature export with the 27 Geo fields from the label files:

```bash
for split in train val test; do
  case "$split" in
    train) n=36312 ;;
    val)   n=4552 ;;
    test)  n=4551 ;;
  esac
  python -m forest_clip.tools.build_semalign_geo_cache \
    --feature_export "artifacts/exports/semalign/${split}_semantic.pt" \
    --split_csv "$DATA_ROOT/验证子数据集/validation_${split}_50species.csv" \
    --train_csv "$TRAIN_CSV" \
    --label_root "$DATA_ROOT/标签" \
    --output "artifacts/caches/forestllava_semalign_geo/${split}.pt" \
    --expected_samples "$n" \
    --expected_species 50
done
```

The command writes `train.pt`, `val.pt`, and `test.pt` together with JSON audit files under `artifacts/caches/forestllava_semalign_geo/`.

### 3.4 Geo calibration

```bash
python -m forest_clip.train.geo.train_semalign_geo_fusion \
  --config configs/stage3/geo_calibration.yaml \
  --source_type fusion \
  --run_name FORESTFUSION-SEMALIGN-GEO-MAINLINE-SEED42 \
  --train_cache artifacts/caches/forestllava_semalign_geo/train.pt \
  --val_cache artifacts/caches/forestllava_semalign_geo/val.pt \
  --test_cache artifacts/caches/forestllava_semalign_geo/test.pt \
  --output_dir artifacts/checkpoints/forestclip_geo \
  --exp_dir outputs/experiments/forestclip/semalign_geo_fusion_50species \
  --seed 42 \
  --selection_top5_weight 0.002
```

After training, place or link the selected checkpoint at the stable path used by Stage 4:

```bash
mkdir -p artifacts/checkpoints/forestclip_geo/seed42
cp artifacts/checkpoints/forestclip_geo/FORESTFUSION-SEMALIGN-GEO-MAINLINE-SEED42/<timestamp>_FORESTFUSION-SEMALIGN-GEO-MAINLINE-SEED42/best_model.pth \
   artifacts/checkpoints/forestclip_geo/seed42/best_model.pth
```

## 4. Stage 4 — connector warm-up and instruction LoRA

The instruction files are distributed in the dataset repository under `instructions/` as gzip-compressed JSONL. The current dataset reader reads plain UTF-8 JSONL, so decompress the files to `data/forestllava_dataset/instructions/` first:

```bash
mkdir -p "$DATA_ROOT/instructions"
gzip -dc <path-to-dataset>/instructions/train.jsonl.gz > "$DATA_ROOT/instructions/train.jsonl"
gzip -dc <path-to-dataset>/instructions/val.jsonl.gz > "$DATA_ROOT/instructions/val.jsonl"
gzip -dc <path-to-dataset>/instructions/val_queries.jsonl.gz > "$DATA_ROOT/instructions/val_queries.jsonl"
```

`configs/stage4/forestllava_rsllava_7b.yaml` defaults to the Geo checkpoint and caches created above. You can also override the cache and checkpoint paths with `FORESTLLAVA_TRAIN_CACHE`, `FORESTLLAVA_VAL_CACHE`, `FORESTLLAVA_TEST_CACHE`, `FORESTLLAVA_GEO_CHECKPOINT`, `FORESTLLAVA_EXPERIMENT_DIR`, and `FORESTLLAVA_CHECKPOINT_DIR`.

### 4.1 Connector warm-up

```bash
python -m forest_llava.train.train_connector_warmup \
  --config configs/stage4/forestllava_rsllava_7b.yaml \
  --train_instructions "$DATA_ROOT/instructions/train.jsonl" \
  --val_instructions "$DATA_ROOT/instructions/val.jsonl" \
  --val_queries "$DATA_ROOT/instructions/val_queries.jsonl"
```

This stage writes `connector.pth` to `artifacts/checkpoints/forestllava_llm/forestllava_v1/connector_warmup/connector.pth`.

### 4.2 Instruction LoRA

```bash
python -m forest_llava.train.train_instruction_lora \
  --config configs/stage4/forestllava_rsllava_7b.yaml \
  --train_instructions "$DATA_ROOT/instructions/train.jsonl" \
  --val_queries "$DATA_ROOT/instructions/val_queries.jsonl" \
  --connector_checkpoint artifacts/checkpoints/forestllava_llm/forestllava_v1/connector_warmup/connector.pth
```

This stage writes the LoRA adapter to `artifacts/checkpoints/forestllava_llm/forestllava_v1/instruction_lora/lora_adapter/` and the updated connector to the same directory.

## Verification

Run the CPU smoke tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

For a quick check of a single entry point:

```bash
python -m forest_clip.train.visual_fusion.train_visual_fusion_v9d_cls --help
python -m forest_llava.train.train_connector_warmup --help
```
