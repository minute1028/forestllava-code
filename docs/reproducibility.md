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

The dataset is distributed via GitHub (https://github.com/minute1028/forestllava-dataset) and the Hugging Face Dataset repository (https://huggingface.co/datasets/minute1028/forestllava-dataset). Prepare `data/forestllava_dataset/` from the released split files, image archives and annotation archives:

```bash
mkdir -p "$DATA_ROOT/验证子数据集" "$DATA_ROOT/遥感影像/光学" "$DATA_ROOT/遥感影像/多光谱" \
         "$DATA_ROOT/遥感影像/SAR" "$DATA_ROOT/标签" "$DATA_ROOT/instructions"

# Official US-50 split CSV files (36,312 / 4,552 / 4,551 samples)
cp <dataset-repo>/splits/us50_formal/train.csv "$TRAIN_CSV"
cp <dataset-repo>/splits/us50_formal/val.csv "$VAL_CSV"
cp <dataset-repo>/splits/us50_formal/test.csv "$TEST_CSV"

# Image shards from the Hugging Face Dataset repository (images/us50/...)
for f in <dataset-hf>/images/us50/optical/part-*.tar; do tar -xf "$f" -C "$DATA_ROOT/遥感影像/光学"; done
for f in <dataset-hf>/images/us50/multispectral/part-*.tar; do tar -xf "$f" -C "$DATA_ROOT/遥感影像/多光谱"; done
for f in <dataset-hf>/images/us50/sar/part-*.tar; do tar -xf "$f" -C "$DATA_ROOT/遥感影像/SAR"; done

# Annotation archives from the Hugging Face Dataset repository (annotations/...)
tar --zstd -xf <dataset-hf>/annotations/labels_json.tar.zst -C "$DATA_ROOT/标签"
tar --zstd -xf <dataset-hf>/annotations/geo_json.tar.zst -C "$DATA_ROOT/标签"

# Species profiles and language-stage instructions from the dataset repository
gzip -dc <dataset-repo>/instructions/species_profiles.json.gz > "$DATA_ROOT/标签/species_profiles_50.json"
gzip -dc <dataset-repo>/instructions/train.jsonl.gz > "$DATA_ROOT/instructions/train.jsonl"
gzip -dc <dataset-repo>/instructions/val.jsonl.gz > "$DATA_ROOT/instructions/val.jsonl"
gzip -dc <dataset-repo>/instructions/val_queries.jsonl.gz > "$DATA_ROOT/instructions/val_queries.jsonl"
gzip -dc <dataset-repo>/instructions/test_queries.jsonl.gz > "$DATA_ROOT/instructions/test_queries.jsonl"
```

The archives contain TIFF patches and `{sample_id}.text.json` / `{sample_id}.auxiliary.json` files at their top level. The split CSV files use the same columns as the dataset repository; `validation_{train,val,test}_50species.csv` are local copies of `splits/us50_formal/{train,val,test}.csv`.

The released mainline checkpoints and LoRA adapter for the US-50 benchmark are available from [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights). Clone that repository separately and move its `checkpoints/` directory to the root of this code repository to populate the released paths used by the configurations and evaluation commands. Training commands write new checkpoints under `outputs/checkpoints/`. Place the required upstream pretrained assets under `artifacts/pretrained/` and `artifacts/adapters/`, or pass explicit path arguments to each command.

## 1. Stage 1 — modality-specific encoders

### Optical

```bash
python -m forestllava.stage1_single_modal.training.optical.train \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --image_dir "$DATA_ROOT/遥感影像/光学" \
  --optical_backbone dinov3_nir \
  --dinov3_model_name vit_large_patch16_dinov3.sat493m \
  --dinov3_checkpoint artifacts/pretrained/DINOv3/timm-vit_large_patch16_dinov3.sat493m \
  --ggt_checkpoint artifacts/pretrained/GGTClip/GGT_6M.pth \
  --clip_model artifacts/pretrained/CLIP/clip-vit-base-patch16 \
  --ckpt_root outputs/checkpoints/stage1/optical \
  --exp_root outputs/experiments/stage1/optical \
  --epochs 60
```

The legacy `remoteclip_nir` route can be selected with `--optical_backbone remoteclip_nir --checkpoint artifacts/pretrained/RemoteCLIP/RemoteCLIP-ViT-L-14.pt`.

### MSI

```bash
python -m forestllava.stage1_single_modal.training.msi.train \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --image_root "$DATA_ROOT/遥感影像" \
  --label_root "$DATA_ROOT/标签" \
  --decur_checkpoint_path artifacts/pretrained/DeCUR/rn50_ssl4eo-s12_ms_decur_ep100.pth \
  --checkpoint_path artifacts/pretrained/GGTClip/GGT_6M.pth \
  --clip_model_name artifacts/pretrained/CLIP/clip-vit-base-patch16 \
  --checkpoint_root outputs/checkpoints/stage1/msi \
  --experiment_root outputs/experiments/stage1/msi
```

### SAR

```bash
python -m forestllava.stage1_single_modal.training.sar.train \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --image_dir "$DATA_ROOT/遥感影像/SAR" \
  --ckpt_root outputs/checkpoints/stage1/sar \
  --exp_root outputs/experiments/stage1/sar
```

The default SAR command warm-starts from `checkpoints/stage1/baselines/sar_warmstart.pth` when that file is present. If it is not, add `--no_effb0_baseline_init` to initialize EfficientNet-B0 from ImageNet without the baseline checkpoint, or pass another local path with `--init_from_effb0_baseline`.

Each Stage-1 run saves `best_model.pth` in its checkpoint root. The published weights use canonical locations `checkpoints/stage1/optical.pth`, `checkpoints/stage1/msi.pth`, and `checkpoints/stage1/sar.pth`. If local training writes timestamped subdirectories, copy or link the selected checkpoint to those paths, or pass the explicit paths to Stage 2 with `--optical_purecls_ckpt`, `--msi_purecls_ckpt`, and `--sar_purecls_ckpt`.

## 2. Stage 2 — ForestFusion classification

```bash
python -m forestllava.stage2_fusion.training.train_classification \
  --config configs/stage2/forestfusion_classification.yaml \
  --optical_purecls_ckpt checkpoints/stage1/optical.pth \
  --msi_purecls_ckpt checkpoints/stage1/msi.pth \
  --sar_purecls_ckpt checkpoints/stage1/sar.pth
```

The YAML file defines the dataset paths, output directories, optimizer, missing-modality sampling, and ForestFusion settings. The checkpoint arguments above are the canonical paths used by the released weight repository; for a local Stage-1 run, replace them with the selected Stage-1 `best_model.pth` files. The canonical Stage-2 checkpoint path used by the released configuration is `checkpoints/stage2/forestfusion.pth`; copy or link the selected `best_model.pth` there after training.

## 3. Stage 3 — semantic alignment and Geo calibration

### 3.1 Single-modal semantic alignment

The single-modal semantic projections are used by the Stage-3 fusion initialization paths. Run the command for each modality (`optical`, `msi`, `sar`):

```bash
python -m forestllava.stage3_semalign_geo.semalign.train_single_modal \
  --modality optical \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --test_csv "$TEST_CSV" \
  --image_root "$DATA_ROOT/遥感影像" \
  --label_root "$DATA_ROOT/标签" \
  --ckpt_root outputs/checkpoints/stage3/semalign/single_modal \
  --exp_root outputs/experiments/stage3/semalign/single_modal
```

For the optical route, also pass `--optical_backbone dinov3_nir` and `--image_encoder_init_checkpoint checkpoints/stage1/optical.pth`; for MSI and SAR, use `--modality msi` and `--modality sar` with their corresponding Stage-1 checkpoints. Use `--help` to see the modality-specific options and loss flags. The released single-modal SemAlign assets used through `--optical_semalign_projector_ckpt` and the corresponding initialization options are `checkpoints/stage3/semalign/optical.pth`, `checkpoints/stage3/semalign/msi.pth`, and `checkpoints/stage3/semalign/sar.pth`. For a local run, pass the selected `best_model.pth` from `outputs/checkpoints/stage3/semalign/single_modal/` or override the initialization paths through CLI arguments.

### 3.2 Fused semantic alignment and feature export

```bash
python -m forestllava.stage3_semalign_geo.semalign.train_fused \
  --config configs/stage3/forestfusion_semalign.yaml \
  --semantic_feature_export_dir artifacts/exports/semalign
```

The YAML file stores the default Stage-2 and Stage-1 initialization checkpoint paths under `training`. If those files are not at the paths in the YAML, pass explicit `--visual_warmup_ckpt`, `--optical_purecls_ckpt`, `--msi_purecls_ckpt`, `--sar_purecls_ckpt`, and `--optical_semalign_projector_ckpt` values. The command exports no-Geo features as `train_semantic.pt`, `val_semantic.pt`, and `test_semantic.pt` under `artifacts/exports/semalign/`.

### 3.3 Build Geo caches

Join each semantic feature export with the 27 Geo fields from the label files:

```bash
for split in train val test; do
  case "$split" in
    train) n=36312 ;;
    val)   n=4552 ;;
    test)  n=4551 ;;
  esac
  python -m forestllava.stage3_semalign_geo.tools.build_semantic_geo_cache \
    --feature_export "artifacts/exports/semalign/${split}_semantic.pt" \
    --split_csv "$DATA_ROOT/验证子数据集/validation_${split}_50species.csv" \
    --train_csv "$TRAIN_CSV" \
    --label_root "$DATA_ROOT/标签" \
    --output "artifacts/caches/forestllava_semalign_geo/${split}.pt" \
    --expected_samples "$n" \
    --expected_species 50
done
```

The command writes `train.pt`, `val.pt`, and `test.pt` together with JSON summary files under `artifacts/caches/forestllava_semalign_geo/`.

### 3.4 Geo calibration

```bash
python -m forestllava.stage3_semalign_geo.geo.train \
  --config configs/stage3/geo_calibration.yaml \
  --source_type fusion \
  --run_name semalign_geo \
  --train_cache artifacts/caches/forestllava_semalign_geo/train.pt \
  --val_cache artifacts/caches/forestllava_semalign_geo/val.pt \
  --test_cache artifacts/caches/forestllava_semalign_geo/test.pt \
  --output_dir outputs/checkpoints/stage3/geo \
  --exp_dir outputs/experiments/stage3/geo/semalign_geo_50species \
  --selection_top5_weight 0.002
```

The shipped `configs/stage3/geo_calibration.yaml` sets `preserve_correct_only: true`, `selection_top5_weight: 0.002`, and `fusion_version: v1`. These are the settings used for the released Stage-3 checkpoint; the command line repeats the validation weight explicitly.

After training, place or link the selected checkpoint at the stable path used by Stage 4:

```bash
mkdir -p outputs/checkpoints/stage3/geo
cp outputs/checkpoints/stage3/geo/semalign_geo/<timestamp>_semalign_geo/best_model.pth \
   checkpoints/stage3/geo/calibration.pth
```

### 3.5 Build Stage-4 semantic evidence caches

Run the frozen Geo calibration model on the three Geo caches to export the semantic evidence caches consumed by Stage-4 language training:

```bash
python -m forestllava.stage4_language.tools.build_semantic_cache \
  --geo_checkpoint checkpoints/stage3/geo/calibration.pth \
  --train_cache artifacts/caches/forestllava_semalign_geo/train.pt \
  --val_cache artifacts/caches/forestllava_semalign_geo/val.pt \
  --test_cache artifacts/caches/forestllava_semalign_geo/test.pt \
  --species_profile "$DATA_ROOT/标签/species_profiles_50.json" \
  --output_dir artifacts/caches/forestllava_semantic_evidence
```

This writes `train.pt`, `val.pt`, and `test.pt` under `artifacts/caches/forestllava_semantic_evidence/`. Stage 4 uses these caches, not the Geo calibration caches directly.

## 4. Stage 4 — connector warm-up and instruction LoRA

The instruction files are distributed in the dataset repository under `instructions/` as gzip-compressed JSONL; Section 0 already decompresses them to `$DATA_ROOT/instructions/`.

`configs/stage4/forestllava_rsllava_7b.yaml` defaults to the Geo checkpoint, the Stage-4 semantic evidence caches and the instruction paths created above. You can also override the cache and checkpoint paths with `FORESTLLAVA_TRAIN_CACHE`, `FORESTLLAVA_VAL_CACHE`, `FORESTLLAVA_TEST_CACHE`, `FORESTLLAVA_GEO_CHECKPOINT`, `FORESTLLAVA_EXPERIMENT_DIR`, and `FORESTLLAVA_CHECKPOINT_DIR`.

### 4.1 Connector warm-up

```bash
python -m forestllava.stage4_language.training.train_connector_warmup \
  --config configs/stage4/forestllava_rsllava_7b.yaml \
  --train_instructions "$DATA_ROOT/instructions/train.jsonl" \
  --val_instructions "$DATA_ROOT/instructions/val.jsonl" \
  --val_queries "$DATA_ROOT/instructions/val_queries.jsonl"
```

This stage writes `outputs/checkpoints/stage4/connector_warmup/connector.pth`. The released warm-up connector is distributed at `checkpoints/stage4/connector_warmup.pth`. When continuing a local run, pass the locally written connector to the next command; when evaluating the released model, use the released path shown under Evaluation.

### 4.2 Instruction LoRA

```bash
python -m forestllava.stage4_language.training.train_instruction_lora \
  --config configs/stage4/forestllava_rsllava_7b.yaml \
  --train_instructions "$DATA_ROOT/instructions/train.jsonl" \
  --val_queries "$DATA_ROOT/instructions/val_queries.jsonl" \
  --connector_checkpoint outputs/checkpoints/stage4/connector_warmup/connector.pth
```

This stage writes the updated connector and the LoRA adapter under `outputs/checkpoints/stage4/instruction_lora/`, with the adapter files in its `lora_adapter/` subdirectory. The released counterparts are at `checkpoints/stage4/instruction_lora/connector.pth` and `checkpoints/stage4/instruction_lora/lora_adapter/`; they are the paths used by the evaluation command below.

## 5. Evaluation

Generate label-free predictions on the test queries and evaluate them with the frozen semantic evidence cache:

```bash
python -m forestllava.stage4_language.evaluation.generate_predictions \
  --config configs/stage4/forestllava_rsllava_7b.yaml \
  --queries "$DATA_ROOT/instructions/test_queries.jsonl" \
  --test_cache artifacts/caches/forestllava_semantic_evidence/test.pt \
  --connector_checkpoint checkpoints/stage4/instruction_lora/connector.pth \
  --lora_adapter checkpoints/stage4/instruction_lora/lora_adapter \
  --output outputs/experiments/stage4/forestllava/test_predictions.jsonl

python -m forestllava.stage4_language.evaluation.eval_forestllava \
  --predictions outputs/experiments/stage4/forestllava/test_predictions.jsonl \
  --test_cache artifacts/caches/forestllava_semantic_evidence/test.pt \
  --queries "$DATA_ROOT/instructions/test_queries.jsonl" \
  --species_profiles "$DATA_ROOT/标签/species_profiles_50.json" \
  --output outputs/experiments/stage4/forestllava/test_metrics.json
```

## Verification

Run the CPU smoke tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

For a quick check of a single entry point:

```bash
python -m forestllava.stage2_fusion.training.train_classification --help
python -m forestllava.stage4_language.training.train_connector_warmup --help
```
