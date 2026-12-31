from typing import Dict, Tuple

import torch
import torch.nn as nn

from .models import GeoTreeClip, adapt_patch_embedding_channels


PATCH_EMBEDDING_KEYS = (
    "temporal_extractor.clip_vit.model.vision_model.embeddings.patch_embedding.weight",
    "temporal_extractor.clip_vit.model.embeddings.patch_embedding.weight",
)


def _remap_clip_vision_key(key: str, model_state: Dict[str, torch.Tensor]) -> str | None:
    """兼容 transformers 新旧 CLIPVisionModel state_dict key。"""
    if key in model_state:
        return key
    candidates = []
    if ".model.vision_model." in key:
        candidates.append(key.replace(".model.vision_model.", ".model."))
    if ".model." in key and ".model.vision_model." not in key:
        candidates.append(key.replace(".model.", ".model.vision_model."))
    for candidate in candidates:
        if candidate in model_state:
            return candidate
    return None


def _unwrap_state_dict(checkpoint: Dict) -> Dict:
    if "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
        return checkpoint["model_state_dict"]
    return checkpoint


def load_geotreeclip_checkpoint(
    checkpoint_path: str,
    device: torch.device | str = "cpu",
    in_channels: int = 12,
    temperature: float = 0.07,
    clip_model_name: str = "openai/clip-vit-base-patch16",
    local_files_only: bool = False,
) -> Tuple[nn.Module, Dict]:
    model = GeoTreeClip(
        temperature=temperature,
        in_channels=in_channels,
        clip_model_name=clip_model_name,
        local_files_only=local_files_only,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = _unwrap_state_dict(checkpoint)
    model_state = model.state_dict()

    loadable_state = {}
    loaded_keys = []
    skipped_keys = []
    adapted_keys = []
    source_patch_shape = None
    target_patch_key = next((key for key in PATCH_EMBEDDING_KEYS if key in model_state), None)
    if target_patch_key is None:
        raise KeyError(f"No patch embedding key found in model_state: {PATCH_EMBEDDING_KEYS}")
    target_patch_shape = tuple(model_state[target_patch_key].shape)

    for key, value in state_dict.items():
        target_key = _remap_clip_vision_key(key, model_state)
        if target_key is None:
            skipped_keys.append(key)
            continue

        target_tensor = model_state[target_key]
        if key in PATCH_EMBEDDING_KEYS or target_key == target_patch_key:
            source_patch_shape = tuple(value.shape)
            adapted_value = adapt_patch_embedding_channels(value, in_channels)
            if tuple(adapted_value.shape) != tuple(target_tensor.shape):
                skipped_keys.append(key)
                continue
            loadable_state[target_key] = adapted_value
            loaded_keys.append(target_key)
            adapted_keys.append(target_key)
            continue

        if tuple(value.shape) != tuple(target_tensor.shape):
            skipped_keys.append(key)
            continue

        loadable_state[target_key] = value
        loaded_keys.append(target_key)

    message = model.load_state_dict(loadable_state, strict=False)
    load_report = {
        "checkpoint_path": checkpoint_path,
        "clip_model_name": clip_model_name,
        "local_files_only": local_files_only,
        "loaded_keys": loaded_keys,
        "skipped_keys": skipped_keys,
        "adapted_keys": adapted_keys,
        "missing_keys_after_load": list(message.missing_keys),
        "unexpected_keys_after_load": list(message.unexpected_keys),
        "source_patch_shape": source_patch_shape,
        "target_patch_shape": target_patch_shape,
    }
    return model.to(device), load_report
