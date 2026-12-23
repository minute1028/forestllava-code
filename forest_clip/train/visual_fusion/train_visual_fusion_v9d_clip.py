"""VisualFusion-v9D Stage B: frozen-GGT semantic alignment.

The final V9D visual core is restored from Stage A without changing its
feature-level fusion path. Formal US-50 runs train the fused and per-sensor
projectors, semantic router, mixing coefficient and CLIP temperature.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Mapping

import torch
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
from forest_clip.model.semclip.common import GGTTextGeoContextEncoder, ProjectionHead
from forest_clip.model.visual_fusion.visual_fusion_v9d import VisualFusionV9D, VisualFusionV9DConfig
import forest_clip.train.fusion.train_visual_ocmrf_v25 as fusion_core


DEFAULT_CKPT_ROOT = "artifacts/checkpoints/forestclip_fusion/visual_fusion_v9d_clip_50species"
DEFAULT_EXP_ROOT = "outputs/experiments/forestclip/visual_fusion_v9d_clip_50species"
_CONFIGS = _PROJECT_ROOT / "configs" / "stage3"
_US50_CONFIG = _CONFIGS / "forestfusion_semalign.yaml"

_DEFAULTS: Dict[str, object] = {
    "groups": 8,
    "bottleneck": 128,
    "fine_bottleneck": 96,
    "weak_fine_init": 0.35,
    "residual_budget_init": 0.14,
    "residual_budget_max": 0.38,
    "uncertain_budget_boost": 0.30,
    "evidence_temperature": 0.08,
    "router_mode": "coupled_null",
    "use_shared_complement": 1,
    "sar_acceptance_floor": 0.10,
    "sar_acceptance_init": 0.80,
    "use_sar_acceptance": 1,
    "use_dual_scale_detail": 1,
    "use_evidence_router": 1,
    "use_missing_adapter": 1,
    "missing_adapter_scale_max": 0.20,
    "taxonomy_weight": 0.72,
    "description_weight": 0.28,
    "optical_semalign_projector_ckpt": "",
    "use_branch_semantic_router": 0,  # Historical and US-200 checkpoint readers.
    "branch_semantic_scale_init": 0.12,
    "branch_semantic_scale_max": 0.35,
}
_OVERRIDES = dict(_DEFAULTS)


def _strip_v9_args(argv: List[str]) -> tuple[Dict[str, object], List[str]]:
    """Parse V9D arguments and load the selected stage configuration."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=_US50_CONFIG)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume")
    for key, default in _DEFAULTS.items():
        parser.add_argument(f"--{key}", type=str if isinstance(default, str) else float, default=None)
    known, remaining = parser.parse_known_args(argv[1:])
    path = known.config.resolve()
    config = fusion_core.load_yaml_config(str(path))
    args = [argv[0], "--config", str(path)]
    if known.seed is not None:
        args.extend(["--seed", str(known.seed)])
    if known.resume:
        args.extend(["--resume", known.resume])
    values = dict(_DEFAULTS)
    for section in ("model", "training", "visual_fusion"):
        for key, value in (config.get(section) or {}).items():
            if key in values:
                values[key] = value
    if path == _US50_CONFIG:
        seed = known.seed if known.seed is not None else config["training"]["seed"]
        sources = config["seed_sources"].get(seed, {})
        # Prepend defaults so explicit CLI paths still win in the shared trainer.
        run_name = config["training"]["run_name"].removesuffix("-SEED42")
        args.extend(["--run_name", f"{run_name}-SEED{seed}"])
        for key, value in sources.items():
            if key in values:
                values[key] = value
            else:
                args.extend([f"--{key}", value])
        if not sources and known.optical_semalign_projector_ckpt is None:
            raise ValueError(f"Provide --optical_semalign_projector_ckpt for seed {seed}.")
    for key in _DEFAULTS:
        value = getattr(known, key)
        if value is not None:
            values[key] = value
    return values, [*args, *remaining]


class VisualFusionV9DCLIP(VisualFusionV9D):
    """Final V9D visual encoder followed by a text-space projector."""

    official_name = "VisualFusion-v9D-SemAlign"
    alignment_trainable_prefixes = (
        "clip_projector.",
        "branch_projectors.",
        "branch_semantic_router.",
        "branch_semantic_scale_logit",
    )

    def __init__(self, *args, **kwargs) -> None:
        del args
        cfg = VisualFusionV9DConfig(
            output_dim=768,
            fusion_dim=768,
            dropout=float(kwargs.get("dropout", 0.10)),
            token_budget_optical=int(kwargs.get("token_budget_optical") or 64),
            token_budget_msi=int(kwargs.get("token_budget_msi") or 72),
            token_budget_sar=int(kwargs.get("token_budget_sar") or 24),
            groups=int(float(_OVERRIDES["groups"])),
            bottleneck=int(float(_OVERRIDES["bottleneck"])),
            fine_bottleneck=int(float(_OVERRIDES["fine_bottleneck"])),
            weak_fine_init=float(_OVERRIDES["weak_fine_init"]),
            residual_budget_init=float(_OVERRIDES["residual_budget_init"]),
            residual_budget_max=float(_OVERRIDES["residual_budget_max"]),
            uncertain_budget_boost=float(_OVERRIDES["uncertain_budget_boost"]),
            evidence_temperature=float(_OVERRIDES["evidence_temperature"]),
            router_mode=str(_OVERRIDES["router_mode"]),
            use_shared_complement=bool(int(float(_OVERRIDES["use_shared_complement"]))),
            sar_acceptance_floor=float(_OVERRIDES["sar_acceptance_floor"]),
            sar_acceptance_init=float(_OVERRIDES["sar_acceptance_init"]),
            use_sar_acceptance=bool(int(float(_OVERRIDES["use_sar_acceptance"]))),
            use_dual_scale_detail=bool(int(float(_OVERRIDES["use_dual_scale_detail"]))),
            use_evidence_router=bool(int(float(_OVERRIDES["use_evidence_router"]))),
            use_missing_adapter=bool(int(float(_OVERRIDES["use_missing_adapter"]))),
            missing_adapter_scale_max=float(_OVERRIDES["missing_adapter_scale_max"]),
        )
        super().__init__(cfg)
        self.clip_projector = ProjectionHead(768, 512, dropout=0.05, projector_type="semantic_residual")
        projector_checkpoint = str(_OVERRIDES["optical_semalign_projector_ckpt"] or "").strip()
        self.optical_projector_init_report = self._load_optical_semantic_projector(projector_checkpoint)
        self.use_branch_semantic_router = bool(int(float(_OVERRIDES["use_branch_semantic_router"])))
        if self.use_branch_semantic_router:
            self.branch_projectors = torch.nn.ModuleDict({
                name: ProjectionHead(768, 512, dropout=0.05, projector_type="semantic_residual")
                for name in ("optical", "msi", "sar")
            })
            # All V9D branches already live in the optical 768-D carrier space.
            # The verified optical bridge is therefore a conservative common initialization.
            for projector in self.branch_projectors.values():
                projector.load_state_dict(self.clip_projector.state_dict(), strict=True)
            self.branch_semantic_router = torch.nn.Sequential(
                torch.nn.LayerNorm(6),
                torch.nn.Linear(6, 24),
                torch.nn.GELU(),
                torch.nn.Linear(24, 3),
            )
            torch.nn.init.zeros_(self.branch_semantic_router[-1].weight)
            torch.nn.init.zeros_(self.branch_semantic_router[-1].bias)
            initial = float(_OVERRIDES["branch_semantic_scale_init"])
            maximum = float(_OVERRIDES["branch_semantic_scale_max"])
            ratio = min(max(initial / max(maximum, 1e-6), 1e-4), 1.0 - 1e-4)
            self.branch_semantic_scale_max = maximum
            self.branch_semantic_scale_logit = torch.nn.Parameter(torch.logit(torch.tensor(ratio)))
        self.context_encoder = GGTTextGeoContextEncoder(
            ggt_checkpoint_path=str(kwargs.get("ggt_checkpoint_path", fusion_core.DEFAULT_GGT_CKPT)),
            clip_model_name=str(kwargs.get("clip_model_name", fusion_core.DEFAULT_CLIP_MODEL)),
            output_dim=512,
            local_files_only=bool(kwargs.get("local_files_only", True)),
            tune_text="frozen",
            tune_geo="frozen",
            prompt_style=str(kwargs.get("prompt_style", "sentence")),
            text_context_mode=str(kwargs.get("text_context_mode", "compact_ensemble_fusion")),
            taxonomy_weight=float(_OVERRIDES["taxonomy_weight"]),
            description_weight=float(_OVERRIDES["description_weight"]),
            use_context_geo=False,
        )
        for parameter in self.context_encoder.parameters():
            parameter.requires_grad_(False)
        self.logit_scale = torch.nn.Parameter(torch.tensor(math.log(1.0 / 0.10)))
        self.geo_fusion_weight = 0.0
        self.use_image_geo = False
        self.use_geo_tokens = False
        self.use_final_geo_fusion = False
        # The shared trainer captures parameter_breakdown before creating its
        # optimizer. Report the actual frozen-core policy from the outset.
        if _OVERRIDES.get("semantic_adapter_tuning"):
            fusion_core.set_alignment_phase_trainability(self, freeze_fusion_core=True, semantic_adapter=True)

    def _load_optical_semantic_projector(self, checkpoint_path: str) -> Dict[str, object]:
        """Initialize the fused semantic bridge from the verified optical GGT alignment."""
        if not checkpoint_path:
            return {"source": "random", "loaded": 0}
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"Optical SemAlign projector checkpoint not found: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("model_state_dict", payload)
        if not isinstance(state, Mapping):
            raise RuntimeError(f"Invalid Optical SemAlign checkpoint: {checkpoint}")
        prefix = "image_projector."
        projector_state = {
            key[len(prefix):]: value
            for key, value in state.items()
            if key.startswith(prefix)
        }
        expected = self.clip_projector.state_dict()
        if set(projector_state) != set(expected):
            missing = sorted(set(expected) - set(projector_state))
            unexpected = sorted(set(projector_state) - set(expected))
            raise RuntimeError(
                "Optical and fusion semantic projectors are not isomorphic: "
                f"missing={missing[:8]} unexpected={unexpected[:8]}"
            )
        for key, value in projector_state.items():
            if tuple(value.shape) != tuple(expected[key].shape):
                raise RuntimeError(
                    f"Optical projector shape mismatch for {key}: "
                    f"{tuple(value.shape)} != {tuple(expected[key].shape)}"
                )
        self.clip_projector.load_state_dict(projector_state, strict=True)
        return {"source": str(checkpoint), "loaded": len(projector_state)}

    def project_semantic(self, feature: torch.Tensor) -> torch.Tensor:
        """Project any trailing 768-D visual axis into the frozen 512-D text space."""
        if feature.size(-1) == 512:
            return F.normalize(feature, dim=-1)
        if feature.size(-1) != 768:
            raise RuntimeError(
                f"V9D SemAlign expects a 768-D pre-CLIP or 512-D semantic feature, got {tuple(feature.shape)}"
            )
        return F.normalize(self.clip_projector(feature), dim=-1)

    def encode_semantic_image(self, opt_feat, msi_feat, sar_feat, **kwargs):
        """Expose both the visual carrier and its unique text-aligned representation."""
        output = super().encode_image(opt_feat, msi_feat, sar_feat, **kwargs)
        visual = output["image_feature"]
        semantic = self.project_semantic(visual)
        branch_weights = None
        if self.use_branch_semantic_router:
            branch_visual = torch.stack([
                self.branch_projectors["optical"](output["optical_global"]),
                self.branch_projectors["msi"](output["msi_global"]),
                self.branch_projectors["sar"](output["sar_global"]),
            ], dim=1)
            branch_visual = F.normalize(branch_visual, dim=-1)
            mask = output["modality_mask"].float()
            carrier_cos = (branch_visual * semantic[:, None]).sum(dim=-1)
            pair_cos = torch.stack([
                (branch_visual[:, 0] * branch_visual[:, 1]).sum(dim=-1),
                (branch_visual[:, 0] * branch_visual[:, 2]).sum(dim=-1),
                (branch_visual[:, 1] * branch_visual[:, 2]).sum(dim=-1),
            ], dim=-1)
            evidence = torch.cat([carrier_cos, pair_cos], dim=-1)
            route_logits = self.branch_semantic_router(evidence.detach()).masked_fill(mask.le(0), -1e4)
            branch_weights = torch.softmax(route_logits, dim=-1) * mask
            branch_weights = branch_weights / branch_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            branch_consensus = (branch_weights.unsqueeze(-1) * branch_visual).sum(dim=1)
            scale = torch.sigmoid(self.branch_semantic_scale_logit) * self.branch_semantic_scale_max
            semantic = F.normalize((1.0 - scale) * semantic + scale * branch_consensus, dim=-1)
        output.update({
            "pre_clip_image_feature": visual,
            "pre_geo_image_feature": visual,
            "semantic_visual_feature": semantic,
            "image_feature": semantic,
            "branch_semantic_weights": branch_weights,
        })
        return output

    def encode_image(self, opt_feat, msi_feat, sar_feat, **kwargs):
        # Public CLIP evaluation and export call encode_image directly.
        return self.encode_semantic_image(opt_feat, msi_feat, sar_feat, **kwargs)

    def encode_context(self, text_data, aux_data, aux_mask):
        return self.context_encoder(text_data, aux_data, aux_mask)["context_feature"]

    def forward(self, opt_feat, msi_feat, sar_feat, text_data, aux_data, aux_mask, **kwargs):
        output = self.encode_image(opt_feat, msi_feat, sar_feat, **kwargs)
        output.update({
            "context_feature": self.encode_context(text_data, aux_data, aux_mask),
            "logit_scale": self.logit_scale.exp().clamp(1.0, 100.0),
        })
        return output

    def train(self, mode: bool = True):
        super().train(mode)
        self.context_encoder.eval()
        return self

    def parameter_breakdown(self):
        breakdown = super().parameter_breakdown()
        for name, module in (
            ("frozen_ggt_context", self.context_encoder),
            ("semantic_projector", self.clip_projector),
        ):
            total = sum(parameter.numel() for parameter in module.parameters())
            trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
            breakdown[name] = {
                "total": total,
                "trainable": trainable,
                "trainable_ratio": 100.0 * trainable / max(total, 1),
            }
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        breakdown["total"] = {
            "total": total,
            "trainable": trainable,
            "trainable_ratio": 100.0 * trainable / max(total, 1),
        }
        breakdown["semantic_projector"]["initialization"] = self.optical_projector_init_report
        if self.use_branch_semantic_router:
            module = torch.nn.ModuleList([self.branch_projectors, self.branch_semantic_router])
            total = sum(parameter.numel() for parameter in module.parameters()) + 1
            trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
            trainable += int(self.branch_semantic_scale_logit.requires_grad)
            breakdown["branch_semantic_router"] = {
                "total": total,
                "trainable": trainable,
                "trainable_ratio": 100.0 * trainable / max(total, 1),
            }
        return breakdown


def validate_run(args) -> None:
    if not args.disable_geo or args.encoder_use_geo or args.use_geo_tokens or args.use_final_geo_fusion:
        raise ValueError("V9D SemAlign forbids Geo on the image side.")
    if int(args.common_dim) != 512:
        raise ValueError("V9D SemAlign output must match the frozen 512-D GGT text space.")
    if Path(args.config) == _US50_CONFIG:
        if not (
            _OVERRIDES["use_branch_semantic_router"] == 1
            and args.semantic_adapter_tuning
            and args.encoder_train_mode == "frozen"
            and args.unfreeze_last_blocks == 0
            and args.freeze_fusion_epochs >= args.epochs
        ):
            raise ValueError("Formal US-50 SemAlign requires branch semantic routing and a frozen visual core.")
        _OVERRIDES["semantic_adapter_tuning"] = True
    # These options are consumed before the shared trainer parser. Persist them with the
    # checkpoint so reconstruction does not depend on a later YAML revision.
    vars(args).update(_OVERRIDES)


def _patch() -> None:
    fusion_core.ForestCLIPOCMRFV25 = VisualFusionV9DCLIP
    fusion_core.ForestCLIPOCMRFV26 = VisualFusionV9DCLIP
    fusion_core.fusion_version_tag = lambda args: "visual_fusion_v9d_semalign"
    fusion_core.fusion_display_name = lambda args: "VisualFusion-v9D-SemAlign"
    fusion_core.fusion_stage_name = lambda args: "visual_fusion_v9d_semantic_alignment"
    fusion_core.validate_fusion_run_config = validate_run
    fusion_core.DEFAULT_CKPT_ROOT = DEFAULT_CKPT_ROOT
    fusion_core.DEFAULT_EXP_ROOT = DEFAULT_EXP_ROOT
    fusion_core.ENCODER_SOURCE_POLICY = (
        "final V9D Stage-A fusion and encoder states; frozen GGT text tower; "
        "trainable semantic projection and temperature; no image-side Geo"
    )


def main() -> None:
    global _OVERRIDES
    _OVERRIDES, stripped = _strip_v9_args(sys.argv)
    for flag in ("--disable_geo", "--no-use_geo_tokens", "--no-use_final_geo_fusion", "--no-encoder_use_geo"):
        if flag not in stripped[1:]:
            stripped.append(flag)
    sys.argv = stripped
    _patch()
    fusion_core.main()


if __name__ == "__main__":
    main()
