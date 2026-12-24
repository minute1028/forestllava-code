"""MSI-specific SemCLIP wrappers.

MSI is not a small variation of optical/SAR in this project.  The project
mainline is spectral-first: PixelSpectral/Perceiver tokens define the MSI
representation, while DeCUR is an auxiliary semantic stabilizer.  The dual-path
wrapper keeps those branches visible for CLIP retrieval without reversing that
research story.

``ForestMSIDualPathSemCLIP`` therefore preserves the spectral-main encoder
embedding as the default image feature and only mixes branch evidence at
retrieval-logit level.  ``top1_preserve`` protects the spectral-main Top-1
decision, while spectral/decur auxiliary logits can reshape Top-5 and hierarchy
coverage.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
import torch.nn.functional as F

from forestllava.stage3_semalign_geo.semalign.common import MultiPositiveInfoNCELoss, ProjectionHead
from forestllava.stage3_semalign_geo.semalign.single_modal import ForestSingleModalSemCLIP


class ForestMSISemCLIP(ForestSingleModalSemCLIP):
    """MSI-specialized import boundary for the historical SemCLIP wrapper."""


class ForestMSIDualPathSemCLIP(ForestSingleModalSemCLIP):
    """MSI dual-path CLIP wrapper with spectral-main late-logit fusion.

    The class preserves the existing SemCLIP public API so the trainer can use
    the same forward/evaluate loops.  The final ``image_feature`` is the
    spectral-main encoder feature when available; DeCUR evidence is injected as
    a bounded semantic auxiliary only in ``retrieval_logits`` and optional
    auxiliary losses.
    """

    def __init__(
        self,
        *args,
        msi_logit_fusion_mode: str = "fixed",
        msi_decur_logit_weight: float = 0.10,
        msi_spectral_logit_weight: float = 0.28,
        msi_main_logit_weight: float = 0.62,
        msi_dual_anchor: str = "spectral_main",
        msi_confidence_gate_scale: float = 8.0,
        msi_confidence_gate_bias: float = 0.0,
        msi_top1_preserve_bias: float = 0.015,
        **kwargs,
    ):
        kwargs = dict(kwargs)
        kwargs["use_msi_branch_alignment"] = True
        kwargs.setdefault("msi_branch_delta_scale_init", 0.0)
        kwargs.setdefault("msi_branch_delta_scale_max", 0.0)
        embed_dim = int(kwargs.get("embed_dim", 512))
        super().__init__(*args, **kwargs)
        if msi_logit_fusion_mode not in {"fixed", "confidence", "top1_preserve"}:
            raise ValueError(f"Unsupported msi_logit_fusion_mode={msi_logit_fusion_mode}")
        if msi_dual_anchor not in {"spectral_main", "spectral", "decur"}:
            raise ValueError(f"Unsupported msi_dual_anchor={msi_dual_anchor}")
        self.msi_logit_fusion_mode = msi_logit_fusion_mode
        self.msi_decur_logit_weight = float(msi_decur_logit_weight)
        self.msi_spectral_logit_weight = float(msi_spectral_logit_weight)
        self.msi_main_logit_weight = float(msi_main_logit_weight)
        self.msi_dual_anchor = msi_dual_anchor
        self.msi_confidence_gate_scale = float(msi_confidence_gate_scale)
        self.msi_confidence_gate_bias = float(msi_confidence_gate_bias)
        self.msi_top1_preserve_bias = float(msi_top1_preserve_bias)
        # The inherited branch projectors exist because use_msi_branch_alignment
        # is forced above.  Keep this as a defensive fallback for unusual
        # projector implementations.
        if self.msi_spectral_projector is None:
            self.msi_spectral_projector = ProjectionHead(embed_dim, embed_dim)
        if self.msi_decur_projector is None:
            self.msi_decur_projector = ProjectionHead(embed_dim, embed_dim)

    @staticmethod
    def _margin_confidence(logits: torch.Tensor) -> torch.Tensor:
        if logits.size(1) < 2:
            return logits.new_zeros((logits.size(0), 1))
        top2 = logits.topk(2, dim=1).values
        return (top2[:, :1] - top2[:, 1:2]).clamp(-10.0, 10.0)

    def _fixed_weights(self, logits: torch.Tensor) -> tuple[float, float, float, torch.Tensor]:
        main_w = max(self.msi_main_logit_weight, 0.0)
        spectral_w = max(self.msi_spectral_logit_weight, 0.0)
        decur_w = max(self.msi_decur_logit_weight, 0.0)
        total = max(main_w + spectral_w + decur_w, 1e-6)
        main_w = main_w / total
        decur_w = decur_w / total
        spectral_w = spectral_w / total
        weights = logits.new_tensor([main_w, spectral_w, decur_w]).view(1, 3).expand(logits.size(0), -1)
        return main_w, spectral_w, decur_w, weights

    def _anchor_logits(
        self,
        main_logits: torch.Tensor,
        spectral_logits: torch.Tensor,
        decur_logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.msi_dual_anchor == "decur":
            return decur_logits
        if self.msi_dual_anchor == "spectral":
            return spectral_logits
        return main_logits

    def _mix_logits(
        self,
        main_logits: torch.Tensor,
        spectral_logits: torch.Tensor,
        decur_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        anchor_logits = self._anchor_logits(main_logits, spectral_logits, decur_logits)
        if self.msi_logit_fusion_mode == "confidence":
            anchor_conf = self._margin_confidence(anchor_logits)
            spectral_conf = self._margin_confidence(spectral_logits)
            anchor_w = torch.sigmoid(
                self.msi_confidence_gate_scale * (anchor_conf - spectral_conf)
                + self.msi_confidence_gate_bias
            )
            residual_w = 1.0 - anchor_w
            decur_share = self.msi_decur_logit_weight / max(self.msi_decur_logit_weight + self.msi_spectral_logit_weight, 1e-6)
            spectral_w = residual_w * (1.0 - decur_share)
            decur_w = residual_w * decur_share
            return (
                anchor_w * anchor_logits + spectral_w * spectral_logits + decur_w * decur_logits,
                torch.cat([anchor_w, spectral_w, decur_w], dim=1),
            )

        main_w, spectral_w, decur_w, weights = self._fixed_weights(main_logits)
        fused = main_w * anchor_logits + spectral_w * spectral_logits + decur_w * decur_logits
        if self.msi_logit_fusion_mode == "top1_preserve" and anchor_logits.size(1) > 0:
            top1_idx = anchor_logits.argmax(dim=1, keepdim=True)
            keep_score = anchor_logits.gather(1, top1_idx) + self.msi_top1_preserve_bias
            mixed_score = fused.gather(1, top1_idx)
            fused = fused.scatter(1, top1_idx, torch.maximum(mixed_score, keep_score))
        return fused, weights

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
        main_image = self.image_projector(out["global_feature"])

        if not isinstance(out.get("spectral_feature"), torch.Tensor) or not isinstance(out.get("decur_feature"), torch.Tensor):
            image = main_image
            if self.image_geo_fusion is not None and geo is not None:
                image = self.image_geo_fusion(image, geo, geo_mask)
            return F.normalize(image, dim=-1), out

        spectral_z = self.msi_spectral_projector(out["spectral_feature"])
        decur_z = self.msi_decur_projector(out["decur_feature"])
        if self.msi_dual_anchor == "decur":
            image = decur_z
        elif self.msi_dual_anchor == "spectral":
            image = spectral_z
        else:
            image = main_image
        spectral_image = spectral_z
        main_image_geo = main_image
        if self.image_geo_fusion is not None and geo is not None:
            image = self.image_geo_fusion(image, geo, geo_mask)
            main_image_geo = self.image_geo_fusion(main_image_geo, geo, geo_mask)
            spectral_image = self.image_geo_fusion(spectral_image, geo, geo_mask)
        image_z = F.normalize(image, dim=-1)

        spectral_image = F.normalize(spectral_image, dim=-1)
        main_image_feature = F.normalize(main_image_geo, dim=-1)
        decur_image = F.normalize(decur_z, dim=-1)
        if self.msi_dual_anchor == "decur":
            decur_image = image_z
        out["spectral_image_feature"] = spectral_image
        out["decur_image_feature"] = decur_image
        out["msi_main_image_feature"] = main_image_feature
        out["msi_dual_path_mode"] = f"{self.msi_dual_anchor}_anchor_logit_fusion"
        out["msi_logit_fusion_mode"] = self.msi_logit_fusion_mode
        out["msi_dual_anchor"] = self.msi_dual_anchor
        out["msi_branch_preserve_loss"] = image_z.new_tensor(0.0)
        if isinstance(out.get("tokens"), torch.Tensor):
            out["msi_semantic_tokens"] = out["tokens"]
        return image_z, out

    def retrieval_logits(
        self,
        image_z: torch.Tensor,
        encoder_out: Mapping[str, torch.Tensor],
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        proto = F.normalize(prototypes.to(device=image_z.device, dtype=image_z.dtype), dim=-1)
        decur_z = encoder_out.get("decur_image_feature")
        spectral_z = encoder_out.get("spectral_image_feature")
        main_z = encoder_out.get("msi_main_image_feature")
        if not isinstance(decur_z, torch.Tensor) or not isinstance(spectral_z, torch.Tensor):
            return super().retrieval_logits(image_z, encoder_out, prototypes)
        if not isinstance(main_z, torch.Tensor):
            main_z = image_z

        main_logits = F.normalize(main_z, dim=-1) @ proto.t()
        decur_logits = F.normalize(decur_z, dim=-1) @ proto.t()
        spectral_logits = F.normalize(spectral_z, dim=-1) @ proto.t()
        fused_logits, weights = self._mix_logits(main_logits, spectral_logits, decur_logits)
        if weights.ndim == 2:
            encoder_out["msi_late_fusion_weights"] = weights.detach()
        return fused_logits

    def _batch_fused_logits(
        self,
        output: Mapping[str, torch.Tensor],
        context: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        decur_z = output.get("decur_image_feature")
        spectral_z = output.get("spectral_image_feature")
        main_z = output.get("msi_main_image_feature", output.get("image_feature"))
        if not isinstance(decur_z, torch.Tensor) or not isinstance(spectral_z, torch.Tensor):
            return None
        if not isinstance(main_z, torch.Tensor):
            return None
        context_z = F.normalize(context, dim=-1)
        main_logits = F.normalize(main_z.float(), dim=-1) @ context_z.float().t()
        decur_logits = F.normalize(decur_z.float(), dim=-1) @ context_z.float().t()
        spectral_logits = F.normalize(spectral_z.float(), dim=-1) @ context_z.float().t()
        fused_logits, weights = self._mix_logits(main_logits, spectral_logits, decur_logits)
        if weights.ndim == 2:
            # Training diagnostics only. Evaluation recomputes the same policy
            # against class prototypes in ``retrieval_logits``.
            output["msi_late_fusion_weights"] = weights.detach()
        return fused_logits

    def compute_dual_path_clip_loss(
        self,
        output: Mapping[str, torch.Tensor],
        species_labels: Optional[torch.Tensor],
        decur_weight: float = 0.30,
        spectral_weight: float = 0.30,
        fused_weight: float = 1.0,
        multi_positive: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Return final/decur/spectral InfoNCE terms for MSI dual-path training."""
        image = output["image_feature"].float()
        context = output["context_feature"].float()
        scale = output["logit_scale"].float()
        loss_fn = MultiPositiveInfoNCELoss(multi_positive=multi_positive)
        final_loss = loss_fn(image, context, scale, species_labels)
        fused_loss = image.new_tensor(0.0)
        fused_logits = self._batch_fused_logits(output, context)
        if fused_weight > 0 and fused_logits is not None:
            logits = fused_logits.float() * scale.clamp(1.0, 100.0)
            if multi_positive and species_labels is not None:
                pos = species_labels.view(-1, 1).eq(species_labels.view(1, -1)).to(logits.dtype)
                loss_i = MultiPositiveInfoNCELoss._multi_positive_ce(logits, pos)
                loss_t = MultiPositiveInfoNCELoss._multi_positive_ce(logits.t(), pos.t())
                fused_loss = 0.5 * (loss_i + loss_t)
            else:
                labels = torch.arange(logits.size(0), device=logits.device)
                fused_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        decur_loss = image.new_tensor(0.0)
        spectral_loss = image.new_tensor(0.0)
        if decur_weight > 0 and isinstance(output.get("decur_image_feature"), torch.Tensor):
            decur_loss = loss_fn(output["decur_image_feature"].float(), context, scale, species_labels)
        if spectral_weight > 0 and isinstance(output.get("spectral_image_feature"), torch.Tensor):
            spectral_loss = loss_fn(output["spectral_image_feature"].float(), context, scale, species_labels)
        total = (
            final_loss
            + image.new_tensor(fused_weight) * fused_loss
            + image.new_tensor(decur_weight) * decur_loss
            + image.new_tensor(spectral_weight) * spectral_loss
        )
        return {
            "total": total,
            "final": final_loss.detach(),
            "fused": fused_loss.detach(),
            "decur": decur_loss.detach(),
            "spectral": spectral_loss.detach(),
        }

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        parts = super().parameter_breakdown()
        parts["msi_dual_path_late_fusion"] = {
            "total": 0,
            "trainable": 0,
            "trainable_ratio": 0.0,
        }
        return parts


class ForestMSISharpBroadSemCLIP(ForestSingleModalSemCLIP):
    """Spectral-main MSI CLIP with a separate Top-5 broadening path.

    The sharp branch is still the project mainline: the PixelSpectral/Perceiver
    embedding is the image feature used by InfoNCE and Top-1.  The broad branch
    is only allowed to add a bounded retrieval-logit residual from DeCUR/local
    evidence, so it can improve Top-5 without replacing the spectral decision.
    """

    def __init__(
        self,
        *args,
        msi_broad_decur_weight: float = 0.35,
        msi_broad_spectral_weight: float = 0.25,
        msi_broad_late_weight: float = 0.20,
        msi_broad_residual_scale_init: float = 0.12,
        msi_broad_residual_scale_max: float = 0.32,
        msi_broad_top1_bias: float = 0.018,
        msi_broad_gate_temperature: float = 0.08,
        **kwargs,
    ):
        kwargs = dict(kwargs)
        kwargs["use_msi_branch_alignment"] = True
        kwargs.setdefault("msi_semantic_fusion_mode", "spectral_feature_anchor_decur_residual")
        kwargs.setdefault("msi_semantic_decur_residual_init", 0.015)
        kwargs.setdefault("msi_semantic_decur_residual_max", 0.055)
        embed_dim = int(kwargs.get("embed_dim", 512))
        super().__init__(*args, **kwargs)
        if self.msi_spectral_projector is None:
            self.msi_spectral_projector = ProjectionHead(embed_dim, embed_dim)
        if self.msi_decur_projector is None:
            self.msi_decur_projector = ProjectionHead(embed_dim, embed_dim)
        self.msi_broad_decur_weight = max(float(msi_broad_decur_weight), 0.0)
        self.msi_broad_spectral_weight = max(float(msi_broad_spectral_weight), 0.0)
        self.msi_broad_late_weight = max(float(msi_broad_late_weight), 0.0)
        self.msi_broad_residual_scale_max = max(float(msi_broad_residual_scale_max), 1e-6)
        init = min(max(float(msi_broad_residual_scale_init), 1e-6), self.msi_broad_residual_scale_max - 1e-6)
        self.msi_broad_residual_scale_logit = torch.nn.Parameter(
            torch.logit(torch.tensor(init / self.msi_broad_residual_scale_max))
        )
        self.msi_broad_top1_bias = float(msi_broad_top1_bias)
        self.msi_broad_gate_temperature = max(float(msi_broad_gate_temperature), 1e-6)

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
        main_image = self.image_projector(out["global_feature"])
        spectral_feature = out.get("spectral_feature")
        decur_feature = out.get("decur_feature")
        if not isinstance(spectral_feature, torch.Tensor):
            image = main_image
            if self.image_geo_fusion is not None and geo is not None:
                image = self.image_geo_fusion(image, geo, geo_mask)
            return F.normalize(image, dim=-1), out

        spectral_z = self.msi_spectral_projector(spectral_feature)
        sharp = spectral_z
        sharp_geo = sharp
        main_geo = main_image
        if self.image_geo_fusion is not None and geo is not None:
            sharp_geo = self.image_geo_fusion(sharp_geo, geo, geo_mask)
            main_geo = self.image_geo_fusion(main_geo, geo, geo_mask)
        image_z = F.normalize(sharp_geo, dim=-1)

        out["msi_main_image_feature"] = F.normalize(main_geo, dim=-1)
        out["spectral_image_feature"] = image_z
        if isinstance(decur_feature, torch.Tensor) and self.msi_broad_decur_weight > 0:
            decur_geo = self.msi_decur_projector(decur_feature)
            if self.image_geo_fusion is not None and geo is not None:
                decur_geo = self.image_geo_fusion(decur_geo, geo, geo_mask)
            # Keep the auxiliary DeCUR broadening branch in the same image+geo
            # semantic geometry as the spectral sharp branch.  Otherwise Top-5
            # residual logits are mixed from two slightly different spaces.
            out["decur_image_feature"] = F.normalize(decur_geo, dim=-1)
        else:
            out.pop("decur_image_feature", None)
            out["msi_decur_disabled"] = image_z.new_tensor(1.0)
        out["msi_branch_preserve_loss"] = (1.0 - F.cosine_similarity(
            F.normalize(main_geo, dim=-1),
            image_z.detach(),
            dim=-1,
        )).mean()
        out["msi_semantic_fusion_mode"] = "sharp_broad_spectral_main"
        out["msi_sharp_broad_mode"] = "spectral_main_bounded_broad_residual"
        if isinstance(out.get("tokens"), torch.Tensor):
            out["msi_semantic_tokens"] = out["tokens"]
        return image_z, out

    @staticmethod
    def _top1_margin(logits: torch.Tensor) -> torch.Tensor:
        if logits.size(1) < 2:
            return logits.new_zeros(logits.size(0), 1)
        top2 = logits.topk(2, dim=1).values
        return (top2[:, :1] - top2[:, 1:2]).clamp_min(0.0)

    def _broad_logits(
        self,
        sharp_logits: torch.Tensor,
        encoder_out: Mapping[str, torch.Tensor],
        proto: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        terms = []
        weights = []
        decur_z = encoder_out.get("decur_image_feature")
        spectral_z = encoder_out.get("spectral_image_feature")
        if isinstance(decur_z, torch.Tensor) and self.msi_broad_decur_weight > 0:
            terms.append(F.normalize(decur_z, dim=-1) @ proto.t())
            weights.append(self.msi_broad_decur_weight)
        if isinstance(spectral_z, torch.Tensor) and self.msi_broad_spectral_weight > 0:
            terms.append(F.normalize(spectral_z, dim=-1) @ proto.t())
            weights.append(self.msi_broad_spectral_weight)
        if (
            self.msi_late_interaction is not None
            and self.msi_broad_late_weight > 0
            and isinstance(encoder_out.get("msi_semantic_tokens"), torch.Tensor)
        ):
            terms.append(self.msi_late_interaction(encoder_out["msi_semantic_tokens"], proto))
            weights.append(self.msi_broad_late_weight)
        if not terms:
            return sharp_logits, {"msi_broad_available": sharp_logits.new_tensor(0.0)}
        w = sharp_logits.new_tensor(weights).view(-1, 1, 1)
        broad = (torch.stack(terms, dim=0) * w).sum(dim=0) / w.sum().clamp_min(1e-6)
        return broad, {"msi_broad_available": sharp_logits.new_tensor(1.0)}

    def retrieval_logits(
        self,
        image_z: torch.Tensor,
        encoder_out: Mapping[str, torch.Tensor],
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        proto = F.normalize(prototypes.to(device=image_z.device, dtype=image_z.dtype), dim=-1)
        sharp_logits = F.normalize(image_z, dim=-1) @ proto.t()
        broad_logits, diag = self._broad_logits(sharp_logits, encoder_out, proto)
        residual = (broad_logits - sharp_logits).clamp(-0.20, 0.20)
        residual_scale = self.msi_broad_residual_scale_max * torch.sigmoid(self.msi_broad_residual_scale_logit)
        confidence = self._top1_margin(sharp_logits)
        gate = torch.sigmoid((self.msi_broad_gate_temperature - confidence) / self.msi_broad_gate_temperature)
        fused = sharp_logits + residual_scale * gate * residual
        if self.msi_broad_top1_bias > 0 and fused.size(1) > 0:
            top1 = sharp_logits.argmax(dim=1, keepdim=True)
            keep_score = sharp_logits.gather(1, top1) + self.msi_broad_top1_bias
            fused = fused.scatter(1, top1, torch.maximum(fused.gather(1, top1), keep_score))
        if isinstance(encoder_out, dict):
            encoder_out["msi_sharp_logits"] = sharp_logits.detach()
            encoder_out["msi_broad_logits"] = broad_logits.detach()
            encoder_out["msi_broad_residual_scale"] = residual_scale.detach()
            encoder_out["msi_broad_gate_mean"] = gate.detach().mean()
            encoder_out.update(diag)
        return fused

    def compute_sharp_broad_loss(
        self,
        output: Mapping[str, torch.Tensor],
        labels: Mapping[str, torch.Tensor],
        species_prototypes: Optional[torch.Tensor],
        hierarchy_maps: Optional[Mapping[str, torch.Tensor]],
        top5_weight: float = 0.12,
        hier_weight: float = 0.08,
        preserve_weight: float = 0.08,
        entropy_weight: float = 0.015,
        temperature: float = 0.07,
    ) -> Dict[str, torch.Tensor]:
        image = output["image_feature"].float()
        zero = image.new_tensor(0.0)
        if species_prototypes is None or species_prototypes.numel() == 0:
            return {"total": zero, "top5": zero, "hier": zero, "preserve": zero, "entropy": zero}
        proto = F.normalize(species_prototypes.to(device=image.device, dtype=image.dtype), dim=-1)
        sharp = F.normalize(image, dim=-1) @ proto.t()
        broad, _ = self._broad_logits(sharp, output, proto)
        final = self.retrieval_logits(image, dict(output), proto)
        species = labels["species"]
        temp = max(float(temperature), 1e-6)
        log_probs = F.log_softmax(broad / temp, dim=-1)
        pos_nll = F.nll_loss(log_probs, species)
        topk = min(5, broad.size(1))
        kth = broad.masked_fill(
            torch.arange(broad.size(1), device=broad.device).view(1, -1).eq(species.view(-1, 1)),
            float("-inf"),
        ).topk(max(1, topk), dim=1).values[:, -1]
        pos = broad.gather(1, species.view(-1, 1)).squeeze(1)
        top5_loss = (F.softplus((kth + 0.025 - pos) / 0.035) * 0.035).mean()
        hier_loss = zero
        if hierarchy_maps is not None and hier_weight > 0:
            class_ids = torch.arange(broad.size(1), device=broad.device).view(1, -1)
            logp = F.log_softmax(broad / temp, dim=-1)
            pieces = [pos_nll]
            for map_key, label_key, weight in (
                ("species_to_genus", "genus", 0.30),
                ("species_to_family", "family", 0.22),
            ):
                class_to_level = hierarchy_maps[map_key].to(broad.device)
                related = class_to_level.view(1, -1).eq(labels[label_key].view(-1, 1)) | class_ids.eq(species.view(-1, 1))
                mass = torch.logsumexp(logp.masked_fill(~related, float("-inf")), dim=-1)
                valid = torch.isfinite(mass)
                if valid.any():
                    pieces.append(broad.new_tensor(weight) * (-mass[valid].mean()))
            hier_loss = sum(pieces) / len(pieces)
        sharp_top1 = sharp.argmax(dim=1, keepdim=True)
        preserve = F.relu(sharp.gather(1, sharp_top1).detach() + 0.012 - final.gather(1, sharp_top1)).mean()
        probs = F.softmax(broad / temp, dim=-1)
        entropy_denom = torch.log(broad.new_tensor(float(max(broad.size(1), 2)))).clamp_min(1e-6)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=1) / entropy_denom
        # Encourage a modestly broader candidate distribution without making it flat.
        entropy_loss = (entropy - 0.42).pow(2).mean()
        total = (
            image.new_tensor(float(top5_weight)) * top5_loss
            + image.new_tensor(float(hier_weight)) * hier_loss
            + image.new_tensor(float(preserve_weight)) * preserve
            + image.new_tensor(float(entropy_weight)) * entropy_loss
        )
        return {
            "total": total,
            "top5": top5_loss.detach(),
            "hier": hier_loss.detach(),
            "preserve": preserve.detach(),
            "entropy": entropy_loss.detach(),
        }

    def parameter_breakdown(self) -> Dict[str, Dict[str, float]]:
        parts = super().parameter_breakdown()
        parts["msi_sharp_broad"] = {
            "total": int(self.msi_broad_residual_scale_logit.numel()),
            "trainable": int(self.msi_broad_residual_scale_logit.numel() if self.msi_broad_residual_scale_logit.requires_grad else 0),
            "trainable_ratio": 100.0 if self.msi_broad_residual_scale_logit.requires_grad else 0.0,
        }
        return parts


__all__ = ["ForestMSISemCLIP", "ForestMSIDualPathSemCLIP", "ForestMSISharpBroadSemCLIP"]
