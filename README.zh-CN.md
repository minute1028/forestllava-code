# Forest-LLaVA 训练代码

English version：[README.md](README.md)

本仓库包含 Forest-LLaVA 四阶段训练代码。第 1 阶段训练 Optical、MSI 和 SAR 编码器，第 2 阶段训练 ForestFusion，第 3 阶段进行语义对齐和地理校准，第 4 阶段训练语言连接器及指令微调模型。

代码、数据集和训练权重分开放置。数据集见 GitHub 数据集仓库 [ForestLLaVA 数据集仓库](https://github.com/minute1028/forestllava-dataset) 与 Hugging Face 数据集仓库 [minute1028/forestllava-dataset](https://huggingface.co/datasets/minute1028/forestllava-dataset)。模型权重见 Hugging Face 模型仓库 [Forest-LLaVA 模型权重](https://huggingface.co/minute1028/forestllava-codeweights)。本 GitHub 代码仓库不存储数据集、检查点或适配器权重。

## 仓库分工

| 平台 | 内容 |
|---|---|
| GitHub 代码仓库 | 训练代码、配置、依赖说明、使用文档和轻量测试 |
| GitHub 数据集仓库 | 数据集说明、划分文件、地理环境记录及影像获取入口 |
| Hugging Face 模型仓库 | [四阶段训练产生的模型权重、适配器及对应模型卡](https://huggingface.co/minute1028/forestllava-codeweights) |

## 目录结构

```text
configs/                    分阶段训练配置
forest_clip/                三模态编码器、ForestFusion、Geo 和相关训练代码
forest_llava/               语言模型连接器、指令微调和评估代码
third_party/geotreeclip/    训练流程使用的 GeoTreeCLIP 模型组件
requirements/               分阶段依赖清单
artifacts/                  本地预训练模型及训练权重的存放位置，不纳入 Git
outputs/                    本地训练输出位置，不纳入 Git
docs/                       依赖、许可证和权重发布说明
tests/                      轻量配置与导入测试
```

模型和训练入口需要的共享组件现已归入对应阶段的正式目录。单样本 TIFF 读取器位于 `forest_clip/data/forest_tif_dataset.py`，ForestFusion 使用的多模态数据集类为 `forest_clip/data/forest_fusion_dataset.py` 中的 `ForestFusionDataset`。MSI 编码器和训练共用模块分别位于 `forest_clip/model/msi/` 与 `forest_clip/train/msi/`。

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

数据和预训练模型权重不随代码仓库分发。默认数据路径为 `data/forestllava_dataset/`，目录结构和字段说明见数据集仓库。划分文件和说明位于 [GitHub 数据集仓库](https://github.com/minute1028/forestllava-dataset)，处理后的影像和标签存档位于 [Hugging Face 数据集仓库](https://huggingface.co/datasets/minute1028/forestllava-dataset)。配置文件中的权重路径以仓库根目录为基准，默认位于 `artifacts/pretrained/`、`artifacts/checkpoints/` 和 `artifacts/adapters/`。第三阶段导出的语义特征和 Geo 缓存默认放在 `artifacts/exports/` 与 `artifacts/caches/`，这些目录同样不纳入 Git。完整的预训练资产路径和来源见 [`docs/pretrained-assets.md`](docs/pretrained-assets.md)，四阶段完整命令、语义特征导出和 Geo 缓存生成步骤见 [`docs/reproducibility.md`](docs/reproducibility.md)。Hugging Face 权重仓库见 [Forest-LLaVA 模型权重](https://huggingface.co/minute1028/forestllava-codeweights)，其中 `manifest.json` 列出各文件的阶段、大小、SHA-256 与上游依赖。详情见 [`artifacts/README.md`](artifacts/README.md) 和 [`docs/weights-release.md`](docs/weights-release.md)。

## 训练入口

从仓库根目录运行脚本。第 3 阶段先训练单模态语义投影，再进行融合语义对齐和 Geo 校准。可用 `--help` 查看参数：

```bash
# 第 1 阶段：单模态编码器
python -m forest_clip.train.optical.train_optical_adapter_v7 --help
python -m forest_clip.train.msi.train_msi_spectral_v7 --help
python -m forest_clip.train.sar.train_sar_v7 --help

# 第 2 阶段：ForestFusion 分类
python -m forest_clip.train.visual_fusion.train_visual_fusion_v9d_cls --help

# 第 3 阶段：语义对齐与 Geo 校准
python -m forest_clip.train.semclip.train_single_modal_semclip --help
python -m forest_clip.train.visual_fusion.train_visual_fusion_v9d_clip \
  --config configs/stage3/forestfusion_semalign.yaml --help
python -m forest_clip.train.geo.train_semalign_geo_fusion --help

# 第 4 阶段：连接器预热与指令 LoRA
python -m forest_llava.train.train_connector_warmup --help
python -m forest_llava.train.train_instruction_lora --help

# 数据缓存、语义证据缓存与评估
python -m forest_clip.tools.build_semalign_geo_cache --help
python -m forest_llava.tools.build_semantic_cache --help
python -m forest_llava.eval.generate_predictions --help
python -m forest_llava.eval.eval_forestllava --help
```

第 4 阶段需要指令数据、第 3 阶段的 Geo 缓存以及由 `forest_llava.tools.build_semantic_cache` 生成的语义证据缓存。配置文件为 `configs/stage4/forestllava_rsllava_7b.yaml`。

运行轻量配置与导入测试：

```bash
python -m unittest discover -s tests -v
```

完整的四阶段命令、Stage 3 语义导出与 Geo 缓存生成步骤、Stage 4 指令文件准备方式见 [`docs/reproducibility.md`](docs/reproducibility.md)。

## 许可证

本仓库由 Forest-LLaVA 项目维护的代码采用 MIT License。第三方组件及预训练、训练权重不在此许可证范围内，按其适用条款使用。详见 [`LICENSE`](LICENSE) 和 [`docs/licensing.md`](docs/licensing.md)。
