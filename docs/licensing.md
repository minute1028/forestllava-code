# Licensing and third-party notices

## Repository code

Forest-LLaVA code is released under the MIT License in [`LICENSE`](../LICENSE).

## Third-party code components

| Component | Location | Upstream source | License / notice |
|---|---|---|---|
| GeoTreeCLIP component | `third_party/geotreeclip/models.py` | Derived from the GlobalGeoTree repository: https://github.com/MUYang99/GlobalGeoTree | Apache License 2.0; full text in `third_party/geotreeclip/LICENSE`. Attribution and modification notice: `NOTICE.md` and the file header. Not covered by the root MIT license. |
| Python dependencies | Installed via `requirements/` and `pyproject.toml` | PyTorch, TorchVision, timm, OpenCLIP, Transformers, PEFT, Accelerate, Rasterio, and other packages | Each package is distributed under its own license. They are not vendored in this repository. |

## Pretrained and external models

External model files are not included and remain subject to their upstream licenses and model cards:

| Model / asset | Upstream source | Notes |
|---|---|---|
| DINOv3 ViT-L/16 SAT493M | https://github.com/facebookresearch/dinov3 | Follow the DINOv3 license and model card. |
| RemoteCLIP ViT-L/14 | https://github.com/LightDXY/RemoteCLIP | Follow the upstream release terms. |
| GGTClip / GlobalGeoTree checkpoint | https://github.com/MUYang99/GlobalGeoTree | Follow the upstream license and attribution requirements. |
| CLIP ViT-B/16 text model and tokenizer | https://huggingface.co/openai/clip-vit-base-patch16 | Follow the model card and upstream license. |
| DeCUR RN50-MS / RN50-SAR checkpoints | DeCUR / SSL4EO-S12 upstream release | Follow the upstream license. |
| NeuralChat 7B | https://huggingface.co/Intel/neural-chat-7b-v3-3 | Follow the model card and license. |
| RS-LLaVA LoRA adapter | RS-LLaVA project release | Follow the upstream license. |

The exact local paths expected by the training code are listed in [`pretrained-assets.md`](pretrained-assets.md).

## Trained weights released by this project

Stage 1–4 checkpoints, the instruction LoRA adapter, model cards, and `manifest.json` are distributed in the Hugging Face model repository [minute1028/forestllava-codeweights](https://huggingface.co/minute1028/forestllava-codeweights). The manifest records each file's stage, size, SHA-256 checksum, required base models, upstream sources, and redistribution status. Project-trained weights are released for research use; upstream components remain subject to their original licenses. Upstream pretrained files are not included in that repository.

## Attribution and redistribution checklist

- Keep the root `LICENSE` with the source code distribution.
- Keep `NOTICE.md`, `third_party/geotreeclip/LICENSE`, `third_party/geotreeclip/README.md`, and the attribution and modification notice in `third_party/geotreeclip/models.py`.
- State the licenses of third-party base models and the project's own trained weights separately in the model card.
