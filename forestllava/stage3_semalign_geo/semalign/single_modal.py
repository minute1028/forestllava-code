"""Single-modal CLIP-style semantic alignment for ForestCLIP.

The module starts from the pretrained single-modal image backbones and changes
the supervision to bidirectional InfoNCE.  Following GGT/GeoTreeCLIP, 27Geo is
treated as an auxiliary modality on the image side:

    image feature + GGT auxiliary feature -> concat fusion -> aligned image

The aligned image embedding is matched to the GGT text embedding.  Context-side
text+geo fusion remains available as an explicit ablation, but the default path
does not hide geo inside the text prototype.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from third_party.geotreeclip.models import AuxiliaryEncoder, AuxiliaryNormalizer, MixedTextEncoder  # noqa: E402
from forestllava.common.data.species_profiles import (  # noqa: E402
    compact_forest_prompt,
    concise_ecocarbon_prompt,
    description_prompt,
    forest_rich_prompt,
    taxonomy_prompt,
)
from forestllava.common.model.hierarchy_heads import HierarchyHeads  # noqa: E402


GGT_AUX_FIELDS = [
    "longitude",
    "latitude",
    "elevation",
    "slope",
    "aspect",
    "soil_moisture_0_5cm",
    "soil_moisture_5_15cm",
    "soil_moisture_15_30cm",
] + [f"bio{i:02d}" for i in range(1, 20)]


def _count_params(module: Optional[nn.Module]) -> Dict[str, float]:
    if module is None:
        return {"total": 0, "trainable": 0, "trainable_ratio": 0.0}
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "trainable_ratio": round(trainable / total * 100.0, 4) if total else 0.0,
    }


def _unwrap_state_dict(checkpoint: Mapping[str, object]) -> Mapping[str, torch.Tensor]:
    state = checkpoint.get("model_state_dict") if isinstance(checkpoint, Mapping) else None
    return state if isinstance(state, Mapping) else checkpoint  # type: ignore[return-value]


def _retrieval_confidence_stats(
    z: torch.Tensor,
    prototypes: Optional[torch.Tensor],
    topk: int = 5,
) -> torch.Tensor:
    """Return semantic reliability stats [max_sim, top1_margin, topk_gap, -entropy].

    z: [B, D] branch embedding, prototypes: [C, D] text prototypes.
    The stats are detached so reliability routing regularizes branch selection
    without turning text prototypes into a second training objective.
    """
    if prototypes is None or prototypes.numel() == 0:
        return z.new_zeros(z.size(0), 4)
    proto = F.normalize(prototypes.to(device=z.device, dtype=z.dtype), dim=-1)
    scores = F.normalize(z, dim=-1) @ proto.t()
    if scores.size(1) < 2:
        max_sim = scores.max(dim=1).values if scores.numel() else z.new_zeros(z.size(0))
        zeros = z.new_zeros(z.size(0))
        return torch.stack([max_sim, zeros, zeros, zeros], dim=-1).detach()
    k = min(max(2, int(topk)), scores.size(1))
    top_values = scores.topk(k, dim=1).values
    max_sim = top_values[:, 0]
    top1_margin = top_values[:, 0] - top_values[:, 1]
    topk_gap = top_values[:, 0] - top_values[:, -1]
    probs = F.softmax(scores * 10.0, dim=1)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1) / math.log(max(scores.size(1), 2))
    return torch.stack([max_sim, top1_margin, topk_gap, -entropy], dim=-1).detach()


class BoundedTextAdapter(nn.Module):
    """Adapt frozen GGT text embeddings with a small bounded residual.
    
    Input and output have shape [B, D]."""

    def __init__(
        self,
        dim: int = 512,
        hidden_dim: int = 128,
        dropout: float = 0.10,
        alpha_init: float = 0.03,
        alpha_max: float = 0.15,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.alpha_max = float(alpha_max)
        init = max(min(float(alpha_init) / max(self.alpha_max, 1e-6), 1.0 - 1e-4), 1e-4)
        self.alpha_logit = nn.Parameter(torch.logit(torch.tensor(init, dtype=torch.float32)))
        self.net = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logit) * self.alpha_max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.net(x)
        return F.normalize(x + self.alpha.to(dtype=x.dtype, device=x.device) * residual, dim=-1)


class GGTTextGeoContextEncoder(nn.Module):
    """Encode taxonomy text and 27 geographic variables into a normalized semantic context.
    
    The output dictionary contains text_feature and context_feature, each with shape [B, 512]."""

    def __init__(
        self,
        ggt_checkpoint_path: str,
        clip_model_name: str,
        output_dim: int = 512,
        local_files_only: bool = True,
        tune_text: str = "last1",
        tune_geo: str = "full",
        geo_scale_init: float = 0.08,
        geo_scale_max: float = 0.30,
        prompt_style: str = "sentence",
        text_context_mode: str = "taxonomy",
        taxonomy_weight: float = 1.0,
        description_weight: float = 0.0,
        use_context_geo: bool = False,
        context_geo_fusion_mode: str = "ggt_concat",
        use_text_adapter: bool = False,
        text_adapter_hidden_dim: int = 128,
        text_adapter_dropout: float = 0.10,
        text_adapter_alpha_init: float = 0.03,
        text_adapter_alpha_max: float = 0.15,
        text_adapter_checkpoint: str = "",
        text_adapter_trainable: bool = False,
    ):
        super().__init__()
        self.output_dim = int(output_dim)
        self.geo_scale_max = float(geo_scale_max)
        self.prompt_style = prompt_style
        self.text_context_mode = text_context_mode
        self.taxonomy_weight = float(taxonomy_weight)
        self.description_weight = float(description_weight)
        self.use_context_geo = bool(use_context_geo)
        if context_geo_fusion_mode not in {"ggt_concat", "residual"}:
            raise ValueError(f"Unsupported context_geo_fusion_mode={context_geo_fusion_mode}")
        self.context_geo_fusion_mode = context_geo_fusion_mode

        self.text_encoder = MixedTextEncoder(
            clip_model_name=clip_model_name,
            local_files_only=local_files_only,
        )
        self.auxiliary_normalizer = AuxiliaryNormalizer()
        self.auxiliary_encoder = AuxiliaryEncoder(hidden_dim=256, out_dim=256)
        self.text_proj = nn.Identity() if output_dim == 512 else nn.Linear(512, output_dim)
        self.geo_proj = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, output_dim),
        )
        self.context_ln = nn.LayerNorm(output_dim)
        self.geo_scale_logit = nn.Parameter(torch.tensor(float(geo_scale_init)))
        self.context_geo_fusion = nn.Sequential(
            nn.LayerNorm(output_dim * 2),
            nn.Linear(output_dim * 2, output_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.text_adapter: Optional[BoundedTextAdapter]
        if use_text_adapter:
            self.text_adapter = BoundedTextAdapter(
                dim=output_dim,
                hidden_dim=text_adapter_hidden_dim,
                dropout=text_adapter_dropout,
                alpha_init=text_adapter_alpha_init,
                alpha_max=text_adapter_alpha_max,
            )
        else:
            self.text_adapter = None

        self.load_report = self._load_ggt_weights(ggt_checkpoint_path)
        if self.text_adapter is not None and text_adapter_checkpoint:
            self.load_report["text_adapter"] = self.load_text_adapter(text_adapter_checkpoint)
        self.configure_trainable(tune_text=tune_text, tune_geo=tune_geo)
        self.set_text_adapter_trainable(text_adapter_trainable)

    def load_text_adapter(self, checkpoint_path: str) -> Dict[str, object]:
        report: Dict[str, object] = {"checkpoint_path": checkpoint_path, "loaded": 0, "missing_checkpoint": False}
        if self.text_adapter is None:
            report["skipped"] = "text_adapter_disabled"
            return report
        if not checkpoint_path or not Path(checkpoint_path).exists():
            report["missing_checkpoint"] = True
            return report
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state = ckpt.get("text_adapter_state_dict", ckpt.get("model_state_dict", ckpt))
        if not isinstance(state, Mapping):
            report["error"] = "invalid_state_dict"
            return report
        own = self.text_adapter.state_dict()
        filtered = {
            k.replace("text_adapter.", "", 1): v
            for k, v in state.items()
            if isinstance(v, torch.Tensor)
        }
        filtered = {
            k: v for k, v in filtered.items()
            if k in own and tuple(own[k].shape) == tuple(v.shape)
        }
        msg = self.text_adapter.load_state_dict(filtered, strict=False)
        report["loaded"] = len(filtered)
        report["missing"] = len(msg.missing_keys)
        report["unexpected"] = len(msg.unexpected_keys)
        return report

    def _load_ggt_weights(self, checkpoint_path: str) -> Dict[str, object]:
        report: Dict[str, object] = {
            "checkpoint_path": checkpoint_path,
            "text_loaded": 0,
            "aux_loaded": 0,
            "geo_proj_loaded": 0,
            "missing_checkpoint": False,
        }
        if not checkpoint_path or not Path(checkpoint_path).exists():
            report["missing_checkpoint"] = True
            return report

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = _unwrap_state_dict(checkpoint)

        text_state = {}
        aux_state = {}
        geo_proj_state = {}
        text_prefixes = ("text_encoder.",)
        aux_prefix = "auxiliary_encoder."
        geo_proj_prefix = "aux_projection."
        for key, value in state.items():
            if not isinstance(value, torch.Tensor):
                continue
            if key.startswith(text_prefixes):
                text_state[key.replace("text_encoder.", "", 1)] = value
            elif key.startswith(aux_prefix):
                aux_state[key.replace(aux_prefix, "", 1)] = value
            elif key.startswith(geo_proj_prefix):
                geo_proj_state[key.replace(geo_proj_prefix, "", 1)] = value

        if text_state:
            msg = self.text_encoder.load_state_dict(text_state, strict=False)
            report["text_loaded"] = len(text_state) - len(msg.unexpected_keys)
            report["text_missing"] = len(msg.missing_keys)
        if aux_state:
            msg = self.auxiliary_encoder.load_state_dict(aux_state, strict=False)
            report["aux_loaded"] = len(aux_state) - len(msg.unexpected_keys)
            report["aux_missing"] = len(msg.missing_keys)
        if geo_proj_state:
            own = self.geo_proj.state_dict()
            geo_proj_state = {
                k: v for k, v in geo_proj_state.items()
                if k in own and tuple(own[k].shape) == tuple(v.shape)
            }
        if geo_proj_state:
            msg = self.geo_proj.load_state_dict(geo_proj_state, strict=False)
            report["geo_proj_loaded"] = len(geo_proj_state) - len(msg.unexpected_keys)
            report["geo_proj_missing"] = len(msg.missing_keys)
        return report

    def configure_trainable(self, tune_text: str = "last1", tune_geo: str = "full") -> None:
        for p in self.text_encoder.parameters():
            p.requires_grad_(False)
        for p in self.auxiliary_encoder.parameters():
            p.requires_grad_(False)
        for p in self.geo_proj.parameters():
            p.requires_grad_(False)

        if tune_text == "full":
            for p in self.text_encoder.parameters():
                p.requires_grad_(True)
        elif tune_text.startswith("last"):
            try:
                n_layers = int(tune_text.replace("last", ""))
            except ValueError:
                n_layers = 1
            encoder = getattr(self.text_encoder.text_encoder, "text_model", None)
            layers = getattr(getattr(encoder, "encoder", None), "layers", None)
            if layers is not None:
                for layer in layers[-max(1, n_layers):]:
                    for p in layer.parameters():
                        p.requires_grad_(True)
            final_ln = getattr(encoder, "final_layer_norm", None)
            if final_ln is not None:
                for p in final_ln.parameters():
                    p.requires_grad_(True)
        elif tune_text in {"frozen", "none"}:
            pass
        else:
            raise ValueError(f"Unsupported tune_text={tune_text}")

        if tune_geo == "full":
            for module in (self.auxiliary_encoder, self.geo_proj):
                for p in module.parameters():
                    p.requires_grad_(True)
        elif tune_geo == "proj":
            for p in self.geo_proj.parameters():
                p.requires_grad_(True)
        elif tune_geo in {"frozen", "none"}:
            pass
        else:
            raise ValueError(f"Unsupported tune_geo={tune_geo}")

        for p in self.context_ln.parameters():
            p.requires_grad_(True)
        for p in self.context_geo_fusion.parameters():
            p.requires_grad_(self.use_context_geo and self.context_geo_fusion_mode == "ggt_concat")
        self.geo_scale_logit.requires_grad_(self.use_context_geo and self.context_geo_fusion_mode == "residual")
        for p in self.text_proj.parameters():
            p.requires_grad_(True)
        if self.text_adapter is not None:
            for p in self.text_adapter.parameters():
                p.requires_grad_(False)

    def set_text_adapter_trainable(self, trainable: bool) -> None:
        if self.text_adapter is None:
            return
        for p in self.text_adapter.parameters():
            p.requires_grad_(bool(trainable))

    @staticmethod
    def _aux_tensor(aux_data: object, aux_mask: Optional[torch.Tensor], device: torch.device) -> torch.Tensor | List[Dict]:
        if isinstance(aux_data, torch.Tensor):
            return aux_data.to(device=device, dtype=torch.float32)
        if isinstance(aux_data, list):
            return aux_data
        if aux_mask is None:
            raise ValueError("aux_mask is required when aux_data is not a tensor")
        return torch.zeros(aux_mask.size(0), len(GGT_AUX_FIELDS), device=device)

    @staticmethod
    def _normalize_aux_tensor(aux: torch.Tensor, aux_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Match GGT AuxiliaryNormalizer for tensor aux input: batch min-max to [-1, 1]."""
        if aux_mask is None:
            aux_mask = torch.ones_like(aux, dtype=torch.bool)
        mask = aux_mask.to(device=aux.device, dtype=torch.bool)
        aux = aux * mask.to(aux.dtype)
        eps = 1e-6
        cols = []
        for idx in range(aux.size(1)):
            valid = aux[mask[:, idx], idx]
            if valid.numel() > 0:
                min_val = valid.min()
                max_val = valid.max()
                if torch.abs(max_val - min_val) < eps:
                    max_val = min_val + 1.0
            else:
                min_val = aux.new_tensor(0.0)
                max_val = aux.new_tensor(1.0)
            col = 2.0 * ((aux[:, idx] - min_val) / (max_val - min_val + eps)) - 1.0
            col = torch.where(mask[:, idx], col, torch.zeros_like(col))
            cols.append(col)
        return torch.stack(cols, dim=1)

    def _format_taxonomy_texts(self, text_data: List[Dict[str, str]], prompt_style: Optional[str] = None) -> List[str]:
        style = prompt_style or self.prompt_style
        if style == "taxonomy":
            style = "sentence"
        if style == "ggt":
            return [
                self.text_encoder.sep_token.join([
                    item.get("level0", ""),
                    item.get("level1_family", ""),
                    item.get("level2_genus", ""),
                    item.get("level3_species", ""),
                ])
                for item in text_data
            ]
        return [
            str(item.get("taxonomy_prompt") or taxonomy_prompt(item, prompt_style=style)).strip()
            for item in text_data
        ]

    def _format_description_texts(self, text_data: List[Dict[str, str]]) -> List[str]:
        return [
            str(item.get("description_prompt") or description_prompt(item)).strip()
            for item in text_data
        ]

    def _format_concise_ecocarbon_texts(self, text_data: List[Dict[str, str]]) -> List[str]:
        return [
            str(item.get("concise_ecocarbon_prompt") or concise_ecocarbon_prompt(item)).strip()
            for item in text_data
        ]

    def _format_forest_rich_texts(self, text_data: List[Dict[str, str]], modality: str = "fusion") -> List[str]:
        key = {
            "optical": "forest_rich_optical_prompt",
            "msi": "forest_rich_msi_prompt",
            "sar": "forest_rich_sar_prompt",
            "geo": "forest_rich_geo_prompt",
            "fusion": "forest_rich_prompt",
        }.get(str(modality or "fusion").lower(), "forest_rich_prompt")
        return [
            str(item.get(key) or forest_rich_prompt(item, modality=modality)).strip()
            for item in text_data
        ]

    def _format_compact_forest_texts(self, text_data: List[Dict[str, str]], modality: str = "fusion") -> List[str]:
        key = {
            "optical": "compact_forest_optical_prompt",
            "msi": "compact_forest_msi_prompt",
            "sar": "compact_forest_sar_prompt",
            "geo": "compact_forest_geo_prompt",
            "fusion": "compact_forest_prompt",
        }.get(str(modality or "fusion").lower(), "compact_forest_prompt")
        return [
            str(item.get(key) or compact_forest_prompt(item, modality=modality)).strip()
            for item in text_data
        ]

    def _encode_prompts(self, texts: List[str], apply_adapter: bool = True) -> torch.Tensor:
        device = next(self.parameters()).device
        inputs = self.text_encoder.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = self.text_encoder.text_encoder(**inputs)
        text = self.text_proj(outputs.pooler_output)
        text = F.normalize(text, dim=-1)
        if apply_adapter and self.text_adapter is not None:
            text = self.text_adapter(text)
        return text

    def _encode_compact_ensemble_texts(self, text_data: List[Dict[str, str]], modality: str) -> torch.Tensor:
        """Encode frozen-GGT-friendly taxonomy + compact ecological prompts.

        The GGT text tower was trained mostly on short taxonomy-like strings.
        This ensemble keeps that anchor and adds only a short ecology/phenology
        prompt, avoiding long descriptive text and geographic leakage.
        """
        tax = F.normalize(self._encode_prompts(self._format_taxonomy_texts(text_data)), dim=-1)
        compact = F.normalize(self._encode_prompts(self._format_compact_forest_texts(text_data, modality=modality)), dim=-1)
        tax_w = float(self.taxonomy_weight)
        compact_w = float(self.description_weight)
        if tax_w <= 0.0 and compact_w <= 0.0:
            tax_w, compact_w = 0.72, 0.28
        elif compact_w <= 0.0:
            compact_w = 0.28
        denom = max(tax_w + compact_w, 1e-6)
        return F.normalize((tax_w / denom) * tax + (compact_w / denom) * compact, dim=-1)

    def encode_text_only_raw(self, text_data: List[Dict[str, str]]) -> torch.Tensor:
        adapter = self.text_adapter
        self.text_adapter = None
        try:
            return self.encode_text_only(text_data)
        finally:
            self.text_adapter = adapter

    def encode_text_only(self, text_data: List[Dict[str, str]]) -> torch.Tensor:
        mode = self.text_context_mode
        if self.prompt_style in {"taxonomy", "description", "taxonomy_description"}:
            mode = self.prompt_style
        if mode in {"sentence", "ggt", "taxonomy"}:
            style = "ggt" if mode == "ggt" else self.prompt_style
            return self._encode_prompts(self._format_taxonomy_texts(text_data, prompt_style=style))
        if mode == "description":
            return self._encode_prompts(self._format_description_texts(text_data))
        if mode == "concise_ecocarbon":
            return self._encode_prompts(self._format_concise_ecocarbon_texts(text_data))
        if mode in {"forest_rich", "forest_rich_fusion", "rich", "rich_fusion"}:
            return self._encode_prompts(self._format_forest_rich_texts(text_data, modality="fusion"))
        if mode in {"forest_rich_optical", "rich_optical"}:
            return self._encode_prompts(self._format_forest_rich_texts(text_data, modality="optical"))
        if mode in {"forest_rich_msi", "rich_msi"}:
            return self._encode_prompts(self._format_forest_rich_texts(text_data, modality="msi"))
        if mode in {"forest_rich_sar", "rich_sar"}:
            return self._encode_prompts(self._format_forest_rich_texts(text_data, modality="sar"))
        if mode in {"forest_rich_geo", "rich_geo", "geo_rich"}:
            return self._encode_prompts(self._format_forest_rich_texts(text_data, modality="geo"))
        if mode in {"compact_forest", "compact_fusion", "forest_compact", "compact"}:
            return self._encode_prompts(self._format_compact_forest_texts(text_data, modality="fusion"))
        if mode in {"compact_optical", "compact_forest_optical"}:
            return self._encode_prompts(self._format_compact_forest_texts(text_data, modality="optical"))
        if mode in {"compact_msi", "compact_forest_msi"}:
            return self._encode_prompts(self._format_compact_forest_texts(text_data, modality="msi"))
        if mode in {"compact_sar", "compact_forest_sar"}:
            return self._encode_prompts(self._format_compact_forest_texts(text_data, modality="sar"))
        if mode in {"compact_geo", "compact_forest_geo"}:
            return self._encode_prompts(self._format_compact_forest_texts(text_data, modality="geo"))
        if mode in {"compact_ensemble", "compact_ensemble_fusion", "clip_compact", "clip_compact_fusion"}:
            return self._encode_compact_ensemble_texts(text_data, modality="fusion")
        if mode in {"compact_ensemble_optical", "clip_compact_optical"}:
            return self._encode_compact_ensemble_texts(text_data, modality="optical")
        if mode in {"compact_ensemble_msi", "clip_compact_msi"}:
            return self._encode_compact_ensemble_texts(text_data, modality="msi")
        if mode in {"compact_ensemble_sar", "clip_compact_sar"}:
            return self._encode_compact_ensemble_texts(text_data, modality="sar")
        if mode in {"compact_ensemble_geo", "clip_compact_geo"}:
            return self._encode_compact_ensemble_texts(text_data, modality="geo")
        if mode != "taxonomy_description":
            raise ValueError(f"Unsupported text_context_mode={mode}")

        tax = F.normalize(self._encode_prompts(self._format_taxonomy_texts(text_data)), dim=-1)
        desc = F.normalize(self._encode_prompts(self._format_description_texts(text_data)), dim=-1)
        tax_w = max(self.taxonomy_weight, 0.0)
        desc_w = max(self.description_weight, 0.0)
        denom = max(tax_w + desc_w, 1e-6)
        return F.normalize((tax_w / denom) * tax + (desc_w / denom) * desc, dim=-1)

    def encode_geo_only(self, aux_data: object, aux_mask: Optional[torch.Tensor]) -> torch.Tensor:
        device = next(self.parameters()).device
        aux = self._aux_tensor(aux_data, aux_mask, device)
        if isinstance(aux, torch.Tensor):
            mask = aux_mask.to(device=device, dtype=torch.bool) if aux_mask is not None else None
            aux_norm = self._normalize_aux_tensor(aux, mask)
        else:
            if aux_mask is None:
                raise ValueError("aux_mask is required for list auxiliary data")
            mask = aux_mask.to(device=device, dtype=torch.bool)
            aux_norm = self.auxiliary_normalizer(aux, mask)
        return self.geo_proj(self.auxiliary_encoder(aux_norm))

    def forward(
        self,
        text_data: List[Dict[str, str]],
        aux_data: object,
        aux_mask: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        text_feature = self.encode_text_only(text_data)
        geo_feature = self.encode_geo_only(aux_data, aux_mask)
        if self.use_context_geo:
            if self.context_geo_fusion_mode == "residual":
                geo_scale = torch.sigmoid(self.geo_scale_logit) * self.geo_scale_max
                context = self.context_ln(text_feature + geo_scale * geo_feature)
            else:
                geo_scale = text_feature.new_tensor(1.0)
                context = self.context_geo_fusion(torch.cat([text_feature, geo_feature], dim=-1))
        else:
            geo_scale = text_feature.new_tensor(0.0)
            context = self.context_ln(text_feature)
        return {
            "text_feature": F.normalize(text_feature, dim=-1),
            "geo_feature": F.normalize(geo_feature, dim=-1),
            "context_feature": F.normalize(context, dim=-1),
            "geo_scale": geo_scale.detach(),
        }

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        parts = {
            "text_encoder": _count_params(self.text_encoder),
            "auxiliary_encoder": _count_params(self.auxiliary_encoder),
            "text_proj": _count_params(self.text_proj),
            "geo_proj": _count_params(self.geo_proj),
            "context_ln": _count_params(self.context_ln),
            "context_geo_fusion": _count_params(self.context_geo_fusion),
            "text_adapter": _count_params(self.text_adapter),
            "geo_scale": {
                "total": int(self.geo_scale_logit.numel()),
                "trainable": int(self.geo_scale_logit.numel()) if self.geo_scale_logit.requires_grad else 0,
                "trainable_ratio": 100.0 if self.geo_scale_logit.requires_grad else 0.0,
            },
        }
        parts["total"] = {
            "total": sum(v["total"] for k, v in parts.items() if k != "total"),
            "trainable": sum(v["trainable"] for k, v in parts.items() if k != "total"),
        }
        parts["total"]["trainable_ratio"] = round(
            parts["total"]["trainable"] / max(parts["total"]["total"], 1) * 100.0,
            4,
        )
        return parts


class ImageGeoResidualFusion(nn.Module):
    """Fuse image features with the GGT-style 27-variable geographic representation.
    
    The output includes a concatenated projection and a residual image feature."""

    def __init__(
        self,
        feature_dim: int,
        ggt_checkpoint_path: str,
        hidden_dim: int = 256,
        dropout: float = 0.10,
        freeze_auxiliary: bool = True,
        fusion_mode: str = "ggt_concat",
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        if fusion_mode not in {"ggt_concat", "residual"}:
            raise ValueError(f"Unsupported image-geo fusion_mode={fusion_mode}")
        self.fusion_mode = fusion_mode
        self.auxiliary_normalizer = AuxiliaryNormalizer()
        self.auxiliary_encoder = AuxiliaryEncoder(hidden_dim=256, out_dim=256)
        self.load_report = self._load_auxiliary_weights(ggt_checkpoint_path)
        if freeze_auxiliary:
            for p in self.auxiliary_encoder.parameters():
                p.requires_grad_(False)
        self.aux_to_feature = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, self.feature_dim),
            nn.GELU(),
        )
        self.geo_fusion = nn.Sequential(
            nn.LayerNorm(self.feature_dim * 2),
            nn.Linear(self.feature_dim * 2, self.feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
        )

    def _load_auxiliary_weights(self, checkpoint_path: str) -> Dict[str, object]:
        report: Dict[str, object] = {"loaded": 0, "skipped": 0, "checkpoint": checkpoint_path}
        if not checkpoint_path or not Path(checkpoint_path).exists():
            report["reason"] = "checkpoint_not_found"
            return report
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = _unwrap_state_dict(checkpoint)
        own = self.auxiliary_encoder.state_dict()
        loadable = {}
        skipped = 0
        prefix = "auxiliary_encoder."
        for key, value in state.items():
            if not isinstance(value, torch.Tensor) or not key.startswith(prefix):
                continue
            target = key[len(prefix):]
            if target in own and tuple(own[target].shape) == tuple(value.shape):
                loadable[target] = value
            else:
                skipped += 1
        self.auxiliary_encoder.load_state_dict(loadable, strict=False)
        report["loaded"] = len(loadable)
        report["skipped"] = skipped
        return report

    @staticmethod
    def _normalize_aux_tensor(aux: torch.Tensor, aux_mask: Optional[torch.Tensor]) -> torch.Tensor:
        return GGTTextGeoContextEncoder._normalize_aux_tensor(aux, aux_mask)

    @staticmethod
    def _aux_tensor(aux_data: object, aux_mask: Optional[torch.Tensor], device: torch.device) -> torch.Tensor | List[Dict]:
        return GGTTextGeoContextEncoder._aux_tensor(aux_data, aux_mask, device)

    def forward(self, image_feature: torch.Tensor, aux_data: object, aux_mask: Optional[torch.Tensor]) -> torch.Tensor:
        device = image_feature.device
        aux = self._aux_tensor(aux_data, aux_mask, device)
        if isinstance(aux, torch.Tensor):
            mask = aux_mask.to(device=device, dtype=torch.bool) if aux_mask is not None else None
            aux_norm = self._normalize_aux_tensor(aux, mask)
            valid_any = mask.any(dim=1, keepdim=True) if mask is not None else torch.ones(aux.size(0), 1, device=device, dtype=torch.bool)
        else:
            if aux_mask is None:
                raise ValueError("aux_mask is required for list auxiliary data")
            mask = aux_mask.to(device=device, dtype=torch.bool)
            aux_norm = self.auxiliary_normalizer(aux, mask)
            valid_any = mask.any(dim=1, keepdim=True)
        aux_feature = self.aux_to_feature(self.auxiliary_encoder(aux_norm))
        fused = self.geo_fusion(torch.cat([image_feature, aux_feature], dim=-1))
        if self.fusion_mode == "residual":
            return image_feature + fused * valid_any.to(dtype=fused.dtype)
        return torch.where(valid_any, fused, image_feature)

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        parts = {
            "auxiliary_encoder": _count_params(self.auxiliary_encoder),
            "aux_to_feature": _count_params(self.aux_to_feature),
            "geo_fusion": _count_params(self.geo_fusion),
        }
        parts["total"] = {
            "total": sum(v["total"] for k, v in parts.items() if k != "total"),
            "trainable": sum(v["trainable"] for k, v in parts.items() if k != "total"),
        }
        parts["total"]["trainable_ratio"] = round(
            parts["total"]["trainable"] / max(parts["total"]["total"], 1) * 100.0,
            4,
        )
        return parts


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 512, dropout: float = 0.05, projector_type: str = "mlp"):
        super().__init__()
        if projector_type not in {"mlp", "linear", "identity", "residual_mlp", "semantic_residual"}:
            raise ValueError(f"Unsupported projector_type={projector_type}")
        self.projector_type = projector_type
        self.residual_alpha: Optional[nn.Parameter] = None
        self.residual_alpha_max = 0.25
        if projector_type == "identity":
            if in_dim != out_dim:
                raise ValueError(f"identity projector requires in_dim == out_dim, got {in_dim} -> {out_dim}")
            self.net = nn.Identity()
        elif projector_type == "linear":
            self.net = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
            )
        elif projector_type in {"residual_mlp", "semantic_residual"}:
            self.base = (
                nn.Identity()
                if in_dim == out_dim
                else nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim))
            )
            self.residual = nn.Sequential(
                nn.LayerNorm(out_dim),
                nn.Linear(out_dim, out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(out_dim, out_dim),
            )
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
            init = 0.08 / self.residual_alpha_max
            self.residual_alpha = nn.Parameter(torch.logit(torch.tensor(init, dtype=torch.float32)))
            if projector_type == "semantic_residual":
                self.semantic_gate = nn.Sequential(
                    nn.LayerNorm(out_dim),
                    nn.Linear(out_dim, max(out_dim // 8, 32)),
                    nn.GELU(),
                    nn.Linear(max(out_dim // 8, 32), out_dim),
                    nn.Sigmoid(),
                )
                nn.init.zeros_(self.semantic_gate[-2].weight)
                nn.init.zeros_(self.semantic_gate[-2].bias)
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(out_dim, out_dim),
                nn.LayerNorm(out_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.projector_type in {"residual_mlp", "semantic_residual"}:
            base = self.base(x)
            assert self.residual_alpha is not None
            alpha = torch.sigmoid(self.residual_alpha).to(dtype=base.dtype, device=base.device) * self.residual_alpha_max
            residual = self.residual(base)
            if self.projector_type == "semantic_residual":
                residual = self.semantic_gate(base) * residual
            return base + alpha * residual
        return self.net(x)


class MSISemanticLateInteraction(nn.Module):
    """Read MSI spectral tokens with text-conditioned queries.
    
    Args:
        tokens: MSI spectral or band-statistic tokens with shape [B, N, D].
        queries: Normalized text or text-plus-Geo prototypes with shape [Q, D].
    
    Returns:
        Retrieval logits with shape [B, Q]."""

    def __init__(self, embed_dim: int = 512, hidden_dim: Optional[int] = None, dropout: float = 0.05):
        super().__init__()
        hidden = int(hidden_dim or embed_dim)
        self.token_key = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden))
        self.token_value = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden))
        self.query_proj = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, hidden))
        self.evidence_proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.scale = hidden ** -0.5
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError(f"Expected MSI tokens [B,N,D], got {tuple(tokens.shape)}")
        if queries.ndim != 2:
            raise ValueError(f"Expected query prototypes [Q,D], got {tuple(queries.shape)}")
        query = self.query_proj(F.normalize(queries, dim=-1))
        key = self.token_key(tokens)
        value = self.token_value(tokens)
        attn = torch.einsum("qd,bnd->bqn", query, key) * self.scale
        attn = torch.softmax(attn, dim=-1)
        evidence = torch.einsum("bqn,bnd->bqd", attn, value)
        evidence = F.normalize(self.evidence_proj(evidence), dim=-1)
        query_norm = F.normalize(queries, dim=-1)
        return torch.einsum("bqd,qd->bq", evidence, query_norm)


class ForestSingleModalSemCLIP(nn.Module):
    """Wrap one image encoder with GGT-style image+geo fusion and text alignment."""

    def __init__(
        self,
        image_encoder: nn.Module,
        image_feature_dim: int,
        ggt_checkpoint_path: str,
        clip_model_name: str,
        embed_dim: int = 512,
        local_files_only: bool = True,
        tune_text: str = "last1",
        tune_geo: str = "full",
        dropout: float = 0.05,
        prompt_style: str = "sentence",
        text_context_mode: str = "taxonomy",
        taxonomy_weight: float = 1.0,
        description_weight: float = 0.0,
        geo_scale_init: float = 0.08,
        geo_scale_max: float = 0.30,
        use_context_geo: bool = False,
        context_geo_fusion_mode: str = "ggt_concat",
        use_text_adapter: bool = False,
        text_adapter_checkpoint: str = "",
        text_adapter_hidden_dim: int = 128,
        text_adapter_dropout: float = 0.10,
        text_adapter_alpha_init: float = 0.03,
        text_adapter_alpha_max: float = 0.15,
        text_adapter_trainable: bool = False,
        use_image_geo_fusion: bool = True,
        image_geo_fusion_mode: str = "ggt_concat",
        freeze_image_geo_auxiliary: bool = True,
        image_projector_type: str = "mlp",
        use_msi_branch_alignment: bool = False,
        msi_branch_gate_mode: str = "mlp",
        msi_branch_feature_dim: int = 512,
        msi_branch_delta_scale_init: float = 0.08,
        msi_branch_delta_scale_max: float = 0.20,
        msi_branch_reliability_temperature: float = 1.0,
        msi_branch_min_main_weight: float = 0.0,
        msi_branch_min_spectral_weight: float = 0.0,
        msi_branch_max_decur_weight: float = 1.0,
        msi_semantic_fusion_mode: str = "branch_delta",
        msi_semantic_decur_residual_init: float = 0.04,
        msi_semantic_decur_residual_max: float = 0.12,
        msi_semantic_spectral_residual_init: float = 0.00,
        msi_semantic_spectral_residual_max: float = 0.06,
        use_msi_semantic_late_interaction: bool = False,
        msi_late_interaction_weight: float = 0.0,
        msi_late_interaction_loss_weight: float = 0.0,
        msi_multi_view_retrieval_weight: float = 0.0,
        msi_multi_view_loss_weight: float = 0.0,
        msi_multi_view_spectral_weight: float = 0.5,
        msi_multi_view_decur_weight: float = 0.25,
        num_level0: int = 4,
        num_family: int = 25,
        num_genus: int = 30,
        num_species: int = 50,
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.image_projector_type = image_projector_type
        self.image_projector = ProjectionHead(
            image_feature_dim,
            embed_dim,
            dropout=dropout,
            projector_type=image_projector_type,
        )
        self.use_msi_branch_alignment = bool(use_msi_branch_alignment)
        if msi_branch_gate_mode not in {"mlp", "prototype_confidence"}:
            raise ValueError(f"Unsupported msi_branch_gate_mode={msi_branch_gate_mode}")
        self.msi_branch_gate_mode = msi_branch_gate_mode
        self.msi_branch_delta_scale_max = float(msi_branch_delta_scale_max)
        self.msi_branch_reliability_temperature = max(float(msi_branch_reliability_temperature), 1e-3)
        self.msi_branch_min_main_weight = max(float(msi_branch_min_main_weight), 0.0)
        self.msi_branch_min_spectral_weight = max(float(msi_branch_min_spectral_weight), 0.0)
        self.msi_branch_max_decur_weight = min(max(float(msi_branch_max_decur_weight), 0.0), 1.0)
        if msi_semantic_fusion_mode not in {
            "branch_delta",
            "spectral_anchor_decur_residual",
            "spectral_feature_anchor_decur_residual",
        }:
            raise ValueError(f"Unsupported msi_semantic_fusion_mode={msi_semantic_fusion_mode}")
        self.msi_semantic_fusion_mode = msi_semantic_fusion_mode
        self.msi_semantic_decur_residual_max = max(float(msi_semantic_decur_residual_max), 0.0)
        self.msi_semantic_spectral_residual_max = max(float(msi_semantic_spectral_residual_max), 0.0)
        if self.use_msi_branch_alignment:
            self.msi_spectral_projector = ProjectionHead(msi_branch_feature_dim, embed_dim, dropout=dropout)
            self.msi_decur_projector = ProjectionHead(msi_branch_feature_dim, embed_dim, dropout=dropout)
            self.msi_branch_gate = nn.Sequential(
                nn.LayerNorm(embed_dim * 3),
                nn.Linear(embed_dim * 3, max(embed_dim // 2, 1)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(embed_dim // 2, 1), 2),
            )
            self.msi_branch_reliability = nn.Sequential(
                nn.LayerNorm(embed_dim * 3 + 12),
                nn.Linear(embed_dim * 3 + 12, max(embed_dim // 2, 1)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(embed_dim // 2, 1), 3),
            )
            self.msi_branch_delta_scale = nn.Parameter(torch.tensor(float(msi_branch_delta_scale_init)))
            self.msi_semantic_decur_residual_scale = nn.Parameter(torch.tensor(float(msi_semantic_decur_residual_init)))
            self.msi_semantic_spectral_residual_scale = nn.Parameter(torch.tensor(float(msi_semantic_spectral_residual_init)))
        else:
            self.msi_spectral_projector = None
            self.msi_decur_projector = None
            self.msi_branch_gate = None
            self.msi_branch_reliability = None
            self.register_buffer("msi_branch_delta_scale", torch.tensor(0.0), persistent=False)
            self.register_buffer("msi_semantic_decur_residual_scale", torch.tensor(0.0), persistent=False)
            self.register_buffer("msi_semantic_spectral_residual_scale", torch.tensor(0.0), persistent=False)
        self.use_msi_semantic_late_interaction = bool(use_msi_semantic_late_interaction)
        self.msi_late_interaction_weight = float(msi_late_interaction_weight)
        self.msi_late_interaction_loss_weight = float(msi_late_interaction_loss_weight)
        self.msi_multi_view_retrieval_weight = max(float(msi_multi_view_retrieval_weight), 0.0)
        self.msi_multi_view_loss_weight = max(float(msi_multi_view_loss_weight), 0.0)
        self.msi_multi_view_spectral_weight = max(float(msi_multi_view_spectral_weight), 0.0)
        self.msi_multi_view_decur_weight = max(float(msi_multi_view_decur_weight), 0.0)
        self.msi_late_interaction = (
            MSISemanticLateInteraction(embed_dim=embed_dim, dropout=dropout)
            if self.use_msi_semantic_late_interaction else None
        )
        self.use_image_geo_fusion = bool(use_image_geo_fusion)
        self.image_geo_fusion = (
            ImageGeoResidualFusion(
                feature_dim=embed_dim,
                ggt_checkpoint_path=ggt_checkpoint_path,
                dropout=max(dropout, 0.10),
                freeze_auxiliary=freeze_image_geo_auxiliary,
                fusion_mode=image_geo_fusion_mode,
            )
            if self.use_image_geo_fusion else None
        )
        self.calibration_heads = HierarchyHeads(
            feature_dim=embed_dim,
            num_level0=num_level0,
            num_family=num_family,
            num_genus=num_genus,
            num_species=num_species,
        )
        self.context_encoder = GGTTextGeoContextEncoder(
            ggt_checkpoint_path=ggt_checkpoint_path,
            clip_model_name=clip_model_name,
            output_dim=embed_dim,
            local_files_only=local_files_only,
            tune_text=tune_text,
            tune_geo=tune_geo,
            prompt_style=prompt_style,
            text_context_mode=text_context_mode,
            taxonomy_weight=taxonomy_weight,
            description_weight=description_weight,
            geo_scale_init=geo_scale_init,
            geo_scale_max=geo_scale_max,
            use_context_geo=use_context_geo,
            context_geo_fusion_mode=context_geo_fusion_mode,
            use_text_adapter=use_text_adapter,
            text_adapter_checkpoint=text_adapter_checkpoint,
            text_adapter_hidden_dim=text_adapter_hidden_dim,
            text_adapter_dropout=text_adapter_dropout,
            text_adapter_alpha_init=text_adapter_alpha_init,
            text_adapter_alpha_max=text_adapter_alpha_max,
            text_adapter_trainable=text_adapter_trainable,
        )
        self.logit_scale = nn.Parameter(torch.tensor(1 / 0.07).log())

    def _encode_image_with_encoder_output(
        self,
        images: torch.Tensor,
        geo: Optional[torch.Tensor] = None,
        geo_mask: Optional[torch.Tensor] = None,
        encoder_geo: Optional[torch.Tensor] = None,
        encoder_geo_mask: Optional[torch.Tensor] = None,
        species_prototypes: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        out = self.image_encoder(images, geo=encoder_geo, geo_mask=encoder_geo_mask)
        image = self.image_projector(out["global_feature"])
        if (
            self.use_msi_branch_alignment
            and self.msi_spectral_projector is not None
            and self.msi_decur_projector is not None
            and self.msi_branch_gate is not None
            and isinstance(out.get("spectral_feature"), torch.Tensor)
            and isinstance(out.get("decur_feature"), torch.Tensor)
        ):
            main_z = F.normalize(image, dim=-1)
            spectral_z = self.msi_spectral_projector(out["spectral_feature"])
            decur_z = self.msi_decur_projector(out["decur_feature"])
            if self.msi_branch_gate_mode == "prototype_confidence" and self.msi_branch_reliability is not None:
                main_stats = _retrieval_confidence_stats(image, species_prototypes)
                spectral_stats = _retrieval_confidence_stats(spectral_z, species_prototypes)
                decur_stats = _retrieval_confidence_stats(decur_z, species_prototypes)
                reliability_logits = self.msi_branch_reliability(torch.cat([
                    image,
                    spectral_z,
                    decur_z,
                    main_stats,
                    spectral_stats,
                    decur_stats,
                ], dim=-1))
                reliability = F.softmax(reliability_logits / self.msi_branch_reliability_temperature, dim=-1)
                main_floor = self.msi_branch_min_main_weight
                spectral_floor = self.msi_branch_min_spectral_weight
                floor_sum = main_floor + spectral_floor
                if floor_sum > 0.0:
                    if floor_sum >= 0.95:
                        scale_floor = 0.95 / floor_sum
                        main_floor *= scale_floor
                        spectral_floor *= scale_floor
                        floor_sum = main_floor + spectral_floor
                    floors = reliability.new_tensor([main_floor, spectral_floor, 0.0]).view(1, 3)
                    reliability = floors + (1.0 - floor_sum) * reliability
                if self.msi_branch_max_decur_weight < 1.0:
                    decur = reliability[:, 2:3]
                    excess = (decur - self.msi_branch_max_decur_weight).clamp_min(0.0)
                    if torch.any(excess > 0):
                        main_spectral = reliability[:, :2]
                        redistribute = main_spectral / main_spectral.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                        reliability = torch.cat([
                            main_spectral + excess * redistribute,
                            decur - excess,
                        ], dim=-1)
                reliability = reliability / reliability.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                gate = reliability[:, 1:3]
                out["msi_branch_reliability"] = reliability.detach()
                out["msi_branch_reliability_stats"] = torch.stack([
                    main_stats.mean(dim=0),
                    spectral_stats.mean(dim=0),
                    decur_stats.mean(dim=0),
                ], dim=0).detach()
            else:
                gate = torch.sigmoid(self.msi_branch_gate(torch.cat([image, spectral_z, decur_z], dim=-1)))
                out["msi_branch_reliability"] = torch.cat([
                    torch.ones_like(gate[:, 0:1]),
                    gate,
                ], dim=-1).detach()
            if self.msi_semantic_fusion_mode in {
                "spectral_anchor_decur_residual",
                "spectral_feature_anchor_decur_residual",
            }:
                # Historical mode keeps the encoder global feature as anchor.
                # The stricter mode uses the PixelSpectral/Perceiver feature
                # itself as the CLIP anchor; DeCUR can only add small residual
                # evidence when it agrees with that spectral anchor.
                if self.msi_semantic_fusion_mode == "spectral_feature_anchor_decur_residual":
                    main_z = F.normalize(spectral_z, dim=-1)
                    image = spectral_z
                decur_scale = self.msi_semantic_decur_residual_scale.clamp(
                    0.0,
                    self.msi_semantic_decur_residual_max,
                )
                spectral_scale = self.msi_semantic_spectral_residual_scale.clamp(
                    0.0,
                    self.msi_semantic_spectral_residual_max,
                )
                decur_residual = decur_z - (decur_z * main_z).sum(dim=-1, keepdim=True) * main_z
                spectral_residual = spectral_z - (spectral_z * main_z).sum(dim=-1, keepdim=True) * main_z
                decur_gate = gate[:, 1:2]
                if self.msi_semantic_fusion_mode == "spectral_feature_anchor_decur_residual":
                    agreement = F.cosine_similarity(spectral_z, decur_z, dim=-1, eps=1e-6).unsqueeze(-1)
                    decur_gate = decur_gate * torch.sigmoid(4.0 * (agreement - 0.05))
                    out["msi_spectral_decur_agreement"] = agreement.detach()
                image = image + decur_scale * decur_gate * decur_residual
                if self.msi_semantic_spectral_residual_max > 0.0:
                    image = image + spectral_scale * gate[:, 0:1] * spectral_residual
                scale = decur_scale
                out["msi_spectral_anchor_feature"] = main_z
                out["msi_semantic_decur_residual_scale"] = decur_scale.detach()
                out["msi_semantic_spectral_residual_scale"] = spectral_scale.detach()
            else:
                scale = self.msi_branch_delta_scale.clamp(0.0, self.msi_branch_delta_scale_max)
                image = image + scale * (gate[:, 0:1] * spectral_z + gate[:, 1:2] * decur_z)
            fused_z = F.normalize(image, dim=-1)
            out["msi_main_image_feature"] = main_z
            out["msi_branch_preserve_loss"] = (1.0 - F.cosine_similarity(fused_z, main_z.detach(), dim=-1)).mean()
            out["spectral_image_feature"] = F.normalize(spectral_z, dim=-1)
            out["decur_image_feature"] = F.normalize(decur_z, dim=-1)
            out["msi_branch_gate"] = gate.detach()
            out["msi_branch_delta_scale"] = scale.detach()
            out["msi_semantic_fusion_mode"] = self.msi_semantic_fusion_mode
        if self.image_geo_fusion is not None and geo is not None:
            image = self.image_geo_fusion(image, geo, geo_mask)
        if self.msi_late_interaction is not None and isinstance(out.get("tokens"), torch.Tensor):
            out["msi_semantic_tokens"] = out["tokens"]
        return F.normalize(image, dim=-1), out

    def encode_image_with_output(
        self,
        images: torch.Tensor,
        geo: Optional[torch.Tensor] = None,
        geo_mask: Optional[torch.Tensor] = None,
        encoder_geo: Optional[torch.Tensor] = None,
        encoder_geo_mask: Optional[torch.Tensor] = None,
        species_prototypes: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self._encode_image_with_encoder_output(
            images,
            geo=geo,
            geo_mask=geo_mask,
            encoder_geo=encoder_geo,
            encoder_geo_mask=encoder_geo_mask,
            species_prototypes=species_prototypes,
        )

    def retrieval_logits(
        self,
        image_z: torch.Tensor,
        encoder_out: Mapping[str, torch.Tensor],
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        proto = F.normalize(prototypes.to(device=image_z.device, dtype=image_z.dtype), dim=-1)
        base_logits = F.normalize(image_z, dim=-1) @ proto.t()
        multi_view_logits = None
        if self.msi_multi_view_retrieval_weight > 0.0:
            view_terms = []
            view_weights = []
            if isinstance(encoder_out.get("spectral_image_feature"), torch.Tensor) and self.msi_multi_view_spectral_weight > 0.0:
                view_terms.append(F.normalize(encoder_out["spectral_image_feature"], dim=-1) @ proto.t())
                view_weights.append(self.msi_multi_view_spectral_weight)
            if isinstance(encoder_out.get("decur_image_feature"), torch.Tensor) and self.msi_multi_view_decur_weight > 0.0:
                view_terms.append(F.normalize(encoder_out["decur_image_feature"], dim=-1) @ proto.t())
                view_weights.append(self.msi_multi_view_decur_weight)
            if view_terms:
                weights = image_z.new_tensor(view_weights).view(-1, 1, 1)
                stacked = torch.stack(view_terms, dim=0)
                multi_view_logits = (stacked * weights).sum(dim=0) / weights.sum().clamp_min(1e-6)
                base_logits = (
                    base_logits
                    + image_z.new_tensor(self.msi_multi_view_retrieval_weight) * multi_view_logits
                ) / (1.0 + image_z.new_tensor(self.msi_multi_view_retrieval_weight))
        if (
            self.msi_late_interaction is None
            or self.msi_late_interaction_weight <= 0.0
            or not isinstance(encoder_out.get("msi_semantic_tokens"), torch.Tensor)
        ):
            return base_logits
        late_logits = self.msi_late_interaction(encoder_out["msi_semantic_tokens"], proto)
        return base_logits + image_z.new_tensor(self.msi_late_interaction_weight) * late_logits

    def encode_image(
        self,
        images: torch.Tensor,
        geo: Optional[torch.Tensor] = None,
        geo_mask: Optional[torch.Tensor] = None,
        encoder_geo: Optional[torch.Tensor] = None,
        encoder_geo_mask: Optional[torch.Tensor] = None,
        species_prototypes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        image, _ = self._encode_image_with_encoder_output(
            images,
            geo=geo,
            geo_mask=geo_mask,
            encoder_geo=encoder_geo,
            encoder_geo_mask=encoder_geo_mask,
            species_prototypes=species_prototypes,
        )
        return image

    def classify_image(self, image_z: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.calibration_heads(image_z)

    def encode_context(
        self,
        text_data: List[Dict[str, str]],
        aux_data: object,
        aux_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return self.context_encoder(text_data, aux_data, aux_mask)["context_feature"]

    def forward(
        self,
        images: torch.Tensor,
        text_data: List[Dict[str, str]],
        aux_data: object,
        aux_mask: Optional[torch.Tensor],
        geo: Optional[torch.Tensor] = None,
        geo_mask: Optional[torch.Tensor] = None,
        species_prototypes: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        image_geo = None
        if not getattr(self, "disable_image_geo_fusion", False) and isinstance(aux_data, torch.Tensor):
            image_geo = aux_data
        image_z, encoder_out = self._encode_image_with_encoder_output(
            images,
            geo=image_geo,
            geo_mask=aux_mask,
            encoder_geo=geo,
            encoder_geo_mask=geo_mask,
            species_prototypes=species_prototypes,
        )
        context = self.context_encoder(text_data, aux_data, aux_mask)
        result = {
            "image_feature": image_z,
            "context_feature": context["context_feature"],
            "text_feature": context["text_feature"],
            "geo_feature": context["geo_feature"],
            "logits": self.classify_image(image_z),
            "logit_scale": self.logit_scale.exp().clamp(1.0, 100.0),
            "geo_scale": context["geo_scale"],
        }
        if (
            self.msi_late_interaction is not None
            and self.msi_late_interaction_loss_weight > 0.0
            and isinstance(encoder_out.get("msi_semantic_tokens"), torch.Tensor)
        ):
            result["msi_late_logits"] = self.logit_scale.exp().clamp(1.0, 100.0) * self.msi_late_interaction(
                encoder_out["msi_semantic_tokens"],
                context["context_feature"],
            )
        if (
            self.msi_multi_view_loss_weight > 0.0
            and self.msi_multi_view_retrieval_weight > 0.0
        ):
            result["msi_multi_view_logits"] = self.logit_scale.exp().clamp(1.0, 100.0) * self.retrieval_logits(
                image_z,
                encoder_out,
                context["context_feature"],
            )
        for key in (
            "rgb_anchor_loss",
            "rgb_anchor_cos",
            "nir_gate_mean",
            "nir_alpha",
            "nir_residual_norm",
            "nir_fusion_mode",
            "use_nir_indices",
            "spectral_image_feature",
            "decur_image_feature",
            "msi_main_image_feature",
            "msi_branch_preserve_loss",
            "msi_branch_gate",
            "msi_branch_reliability",
            "msi_branch_reliability_stats",
            "msi_branch_delta_scale",
            "msi_spectral_anchor_feature",
            "msi_spectral_decur_agreement",
            "msi_semantic_decur_residual_scale",
            "msi_semantic_spectral_residual_scale",
            "msi_semantic_fusion_mode",
            "msi_semantic_tokens",
            "trait_token_count",
            "band_stat_token_count",
            "decur_alpha",
            "fusion_residual_scale",
        ):
            if key in encoder_out:
                result[key] = encoder_out[key]
        return result

    def parameter_groups(
        self,
        image_lr: float,
        projector_lr: float,
        text_lr: float,
        geo_lr: float,
    ) -> List[Dict[str, object]]:
        groups = [
            {"params": [], "lr": image_lr, "name": "image_encoder"},
            {"params": [], "lr": projector_lr, "name": "image_projector"},
            {"params": [], "lr": text_lr, "name": "text_tower"},
            {"params": [], "lr": geo_lr, "name": "geo_tower"},
        ]
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("image_encoder."):
                groups[0]["params"].append(param)
            elif (
                name.startswith("image_projector.")
                or name.startswith("calibration_heads.")
                or name.startswith("msi_")
                or name == "logit_scale"
            ):
                groups[1]["params"].append(param)
            elif name.startswith("context_encoder.text") or name.startswith("context_encoder.context_ln"):
                groups[2]["params"].append(param)
            else:
                groups[3]["params"].append(param)
        return [g for g in groups if g["params"]]

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        parts = {
            "image_encoder": _count_params(self.image_encoder),
            "image_projector": _count_params(self.image_projector),
            "msi_spectral_projector": _count_params(self.msi_spectral_projector),
            "msi_decur_projector": _count_params(self.msi_decur_projector),
            "msi_branch_gate": _count_params(self.msi_branch_gate),
            "msi_branch_reliability": _count_params(self.msi_branch_reliability),
            "msi_late_interaction": _count_params(self.msi_late_interaction),
            "msi_multi_view_retrieval": {
                "total": 0,
                "trainable": 0,
                "trainable_ratio": 0.0,
            },
            "image_geo_fusion": _count_params(self.image_geo_fusion),
            "calibration_heads": _count_params(self.calibration_heads),
            "context_encoder": _count_params(self.context_encoder),
        }
        parts["context_encoder_detail"] = self.context_encoder.parameter_breakdown()
        parts["total"] = {
            "total": sum(v["total"] for k, v in parts.items() if k != "total" and k != "context_encoder_detail"),
            "trainable": sum(v["trainable"] for k, v in parts.items() if k != "total" and k != "context_encoder_detail")
            + int(self.logit_scale.numel()),
        }
        parts["total"]["trainable_ratio"] = round(
            parts["total"]["trainable"] / max(parts["total"]["total"], 1) * 100.0,
            4,
        )
        return parts


class MultiPositiveInfoNCELoss(nn.Module):
    """Classic symmetric CLIP InfoNCE with optional same-class positives."""

    def __init__(self, multi_positive: bool = True):
        super().__init__()
        self.multi_positive = bool(multi_positive)

    @staticmethod
    def _multi_positive_ce(logits: torch.Tensor, pos_mask: torch.Tensor) -> torch.Tensor:
        log_prob = logits - logits.logsumexp(dim=1, keepdim=True)
        denom = pos_mask.sum(dim=1).clamp_min(1.0)
        return -((pos_mask * log_prob).sum(dim=1) / denom).mean()

    def forward(
        self,
        image_z: torch.Tensor,
        context_z: torch.Tensor,
        logit_scale: torch.Tensor,
        species_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = logit_scale * image_z @ context_z.t()
        if self.multi_positive and species_labels is not None:
            pos = species_labels.view(-1, 1).eq(species_labels.view(1, -1)).to(logits.dtype)
            loss_i2t = self._multi_positive_ce(logits, pos)
            loss_t2i = self._multi_positive_ce(logits.t(), pos.t())
            return 0.5 * (loss_i2t + loss_t2i)
        labels = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
