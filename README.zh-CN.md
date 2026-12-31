# Forest-LLaVA 训练代码

English version：[README.md](README.md)

本仓库包含 Forest-LLaVA 四阶段训练代码。第 1 阶段训练 ForestCLIP 的 Optical、MSI 和 SAR 编码器，第 2 阶段训练 ForestFusion，第 3 阶段进行 SemAlign 和 Geo Calibration，第 4 阶段训练语言连接器及指令微调的 Forest-LLaVA 模型。另提供可选的 AutoGeo 环境获取与冻结检查点空间先验消融评估代码，不参与四阶段训练，详见 [`forestllava/autogeo/README.md`](forestllava/autogeo/README.md)。

代码、数据集和训练权重分开放置。数据集见 GitHub 数据集仓库 [ForestLLaVA 数据集仓库](https://github.com/minute1028/forestllava-dataset) 与 Hugging Face 数据集仓库 [minute1028/forestllava-dataset](https://huggingface.co/datasets/minute1028/forestllava-dataset)。模型权重见 Hugging Face 模型仓库 [Forest-LLaVA 模型权重](https://huggingface.co/minute1028/forestllava-codeweights)。本 GitHub 代码仓库不存储数据集、检查点或适配器权重。

## 仓库分工

| 平台 | 内容 |
|---|---|
| GitHub 代码仓库 | 训练代码、配置、依赖说明、使用文档 |
| GitHub 数据集仓库 | 数据集说明、划分文件、地理环境记录及影像获取入口 |
| Hugging Face 模型仓库 | [四阶段训练产生的模型权重、适配器及对应模型卡](https://huggingface.co/minute1028/forestllava-codeweights) |

## 目录结构

```text
configs/                    分阶段训练配置与 AutoGeo 环境获取/评估配置
forestllava/
  autogeo/                  AutoGeo 环境提供器、字段契约与消融工具
  common/                   共享数据集、损失与模型基础模块
  stage1_single_modal/      Optical、MSI、SAR 编码器及训练代码
  stage2_fusion/            ForestFusion 模型与分类训练
  stage3_semalign_geo/      SemAlign、Geo Calibration 及语义/Geo 缓存工具
  stage4_language/          连接器、指令 LoRA、生成与评估
third_party/geotreeclip/    训练流程使用的 GeoTreeCLIP 模型组件
requirements/               分阶段依赖清单
artifacts/                  本地上游预训练模型、初始化适配器与 AutoGeo 输入，不纳入 Git
checkpoints/                从 Hugging Face 下载的公开项目权重，不纳入 Git
outputs/                    新训练产生的检查点、日志与实验结果，不纳入 Git
docs/                       依赖、许可证和权重发布说明
```

模型和训练入口需要的共享组件位于对应阶段的目录。单样本 TIFF 读取器位于 `forestllava/common/data/forest_tif_dataset.py`，ForestFusion 使用的多模态数据集类为 `forestllava/common/data/forest_fusion_dataset.py` 中的 `ForestFusionDataset`。MSI 编码器和训练共用模块分别位于 `forestllava/stage1_single_modal/msi/` 与 `forestllava/stage1_single_modal/training/msi/`。

阶段二训练入口为 `forestllava.stage2_fusion.training.train_classification`；阶段三通过 `forestllava.stage3_semalign_geo.semalign.train_fused` 提供融合 SemAlign 训练入口。

## 环境与安装

仓库提供 `environment.yml`，可创建与开发环境相近的 Conda 环境。配置为 Python 3.10、PyTorch 2.8.0、TorchVision 0.23.0，以及 CUDA 12.8 对应的 PyTorch wheel。请从仓库根目录运行：

```bash
conda env create -f environment.yml
conda activate forestllava
```

若使用不同系统、CUDA 版本或 CPU 环境，请自行创建 Python 环境，并先安装与本机匹配的 PyTorch，再安装需要阶段的依赖：

```bash
pip install -r requirements/stage1.txt
pip install -r requirements/stage2.txt
pip install -r requirements/stage3.txt
pip install -r requirements/stage4.txt
```

所有阶段的依赖可通过 `pip install -r requirements/all.txt` 安装。完整版本范围和环境设置见 [`docs/dependencies.md`](docs/dependencies.md)。

## 数据集与模型文件

数据和模型权重不随代码仓库分发。默认数据路径为 `data/forestllava_dataset/`，目录结构和字段说明见数据集仓库。划分文件和说明位于 [GitHub 数据集仓库](https://github.com/minute1028/forestllava-dataset)，处理后的影像和标签存档位于 [Hugging Face 数据集仓库](https://huggingface.co/datasets/minute1028/forestllava-dataset)。上游预训练模型和初始化适配器分别放在 `artifacts/pretrained/` 与 `artifacts/adapters/`。公开项目权重由 [Forest-LLaVA 模型权重](https://huggingface.co/minute1028/forestllava-codeweights) 单独发布：单独克隆该仓库，再将其 `checkpoints/` 目录移动到代码仓库根目录，即可使用配置中的默认权重路径。新训练输出统一写到 `outputs/checkpoints/`。第三阶段语义特征与 Geo 缓存默认放在 `artifacts/exports/` 和 `artifacts/caches/`。上述权重、数据和输出目录均不纳入 Git。完整的权重布局见 [`docs/weights-release.md`](docs/weights-release.md)，上游文件及来源见 [`docs/pretrained-assets.md`](docs/pretrained-assets.md)，四阶段命令见 [`docs/reproducibility.md`](docs/reproducibility.md)。

## 训练入口

从仓库根目录运行脚本。第 3 阶段先训练单模态语义投影，再进行融合 SemAlign 与 Geo Calibration。可用 `--help` 查看参数：

```bash
# 第 1 阶段：单模态编码器
python -m forestllava.stage1_single_modal.training.optical.train --help
python -m forestllava.stage1_single_modal.training.msi.train --help
python -m forestllava.stage1_single_modal.training.sar.train --help

# 第 2 阶段：ForestFusion 分类
python -m forestllava.stage2_fusion.training.train_classification --help

# 第 3 阶段：SemAlign 与 Geo Calibration
python -m forestllava.stage3_semalign_geo.semalign.train_single_modal --help
python -m forestllava.stage3_semalign_geo.semalign.train_fused \
  --config configs/stage3/forestfusion_semalign.yaml --help
python -m forestllava.stage3_semalign_geo.geo.train --help

# 第 4 阶段：连接器预热与指令 LoRA
python -m forestllava.stage4_language.training.train_connector_warmup --help
python -m forestllava.stage4_language.training.train_instruction_lora --help

# 数据缓存、语义证据缓存与评估
python -m forestllava.stage3_semalign_geo.tools.build_semantic_geo_cache --help
python -m forestllava.stage4_language.tools.build_semantic_cache --help
python -m forestllava.stage4_language.evaluation.generate_predictions --help
python -m forestllava.stage4_language.evaluation.eval_forestllava --help
```

第 4 阶段需要指令数据、第 3 阶段的 Geo 缓存以及由 `forestllava.stage4_language.tools.build_semantic_cache` 生成的语义证据缓存。配置文件为 `configs/stage4/forestllava_rsllava_7b.yaml`。

完整的四阶段命令、Stage 3 语义导出与 Geo 缓存生成步骤、Stage 4 指令文件准备方式见 [`docs/reproducibility.md`](docs/reproducibility.md)。

## 许可证

本仓库由 Forest-LLaVA 项目维护的代码采用 MIT License。第三方组件及预训练、训练权重不在此许可证范围内，按其适用条款使用。详见 [`LICENSE`](LICENSE) 和 [`docs/licensing.md`](docs/licensing.md)。
