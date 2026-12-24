"""Forest-LLaVA model wrapper for injecting semantic evidence into a causal language model."""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from forestllava.stage4_language.model.connector import SemanticEvidenceConnector

IGNORE_INDEX = -100


class ForestLLaVA(nn.Module):
    """Frozen language model with a trainable semantic evidence connector."""

    def __init__(
        self,
        language_model: nn.Module,
        fused_token_id: int,
        geo_token_id: int,
        semantic_dim: int = 512,
        llm_hidden: Optional[int] = None,
        connector_dropout: float = 0.0,
        connector_hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.language_model = language_model
        self.fused_token_id = int(fused_token_id)
        self.geo_token_id = int(geo_token_id)
        hidden = int(llm_hidden if llm_hidden is not None else self._infer_hidden(language_model))
        self.connector = SemanticEvidenceConnector(
            semantic_dim, hidden, connector_dropout, projector_hidden=connector_hidden_dim
        )

    @staticmethod
    def _infer_hidden(language_model: nn.Module) -> int:
        config = getattr(language_model, "config", None)
        for attr in ("hidden_size", "n_embd", "d_model"):
            if config is not None and getattr(config, attr, None):
                return int(getattr(config, attr))
        embed = language_model.get_input_embeddings()
        return int(embed.embedding_dim)

    # Freeze and unfreeze model components.
    def freeze_for_connector_warmup(self) -> None:
        """Freeze the language model and train only the connector projections and type embeddings."""
        for parameter in self.language_model.parameters():
            parameter.requires_grad_(False)
        for parameter in self.connector.parameters():
            parameter.requires_grad_(True)

    def set_connector_trainable(self, trainable: bool) -> None:
        for parameter in self.connector.parameters():
            parameter.requires_grad_(trainable)

    def _inject_evidence(
        self,
        input_ids: torch.Tensor,
        evidence_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Replace fused and Geo placeholders with projected evidence tokens."""
        embed = self.language_model.get_input_embeddings()
        inputs_embeds = embed(input_ids).clone()
        fused_mask = input_ids.eq(self.fused_token_id)
        geo_mask = input_ids.eq(self.geo_token_id)
        if int(fused_mask.sum()) != input_ids.size(0) or int(geo_mask.sum()) != input_ids.size(0):
            raise ValueError(
                "每个样本必须恰好包含一个 <fused_semantic> 和一个 <geo_semantic> 占位符 "
                f"(fused={int(fused_mask.sum())}, geo={int(geo_mask.sum())}, B={input_ids.size(0)})"
            )
        dtype = inputs_embeds.dtype
        # Flatten the Boolean mask in row-major order; each row has one True value aligned with the batch.
        inputs_embeds[fused_mask] = evidence_tokens[:, 0].to(dtype)
        inputs_embeds[geo_mask] = evidence_tokens[:, 1].to(dtype)
        return inputs_embeds

    def build_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        semantic_feature: torch.Tensor,
        geo_semantic_feature: torch.Tensor,
        geo_reliability: torch.Tensor,
        semantic_source: Sequence[str],
        geo_available: torch.Tensor,
        disable_visual_evidence: bool = False,
        disable_geo_evidence: bool = False,
    ) -> torch.Tensor:
        evidence = self.connector(
            semantic_feature, geo_semantic_feature, geo_reliability, semantic_source, geo_available
        )
        # Inference-time input masking preserves placeholder positions and language context while masking the
        # continuous evidence vector without retraining or changing candidate text.
        if disable_visual_evidence:
            evidence = evidence.clone()
            evidence[:, 0] = 0
        if disable_geo_evidence:
            evidence = evidence.clone()
            evidence[:, 1] = 0
        return self._inject_evidence(input_ids, evidence)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        semantic_feature: torch.Tensor,
        geo_semantic_feature: torch.Tensor,
        geo_reliability: torch.Tensor,
        semantic_source: Sequence[str],
        geo_available: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        loss_weights: Optional[torch.Tensor] = None,
        available_modalities: Optional[List[str]] = None,
    ):
        inputs_embeds = self.build_inputs_embeds(
            input_ids, semantic_feature, geo_semantic_feature, geo_reliability, semantic_source, geo_available
        )
        # Weighted SFT computes CE below; avoid calculating an unused default
        # mean CE inside the 7B language model first.
        lm_labels = labels if loss_weights is None else None
        output = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=lm_labels,
        )
        if labels is not None and loss_weights is not None:
            shift_logits = output.logits[:, :-1].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            shift_weights = loss_weights[:, 1:].contiguous().to(shift_logits.device).float()
            token_loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=IGNORE_INDEX,
                reduction="none",
            ).view_as(shift_labels)
            valid = shift_labels.ne(IGNORE_INDEX)
            effective_weights = shift_weights * valid
            output.loss = (token_loss * effective_weights).sum() / effective_weights.sum().clamp_min(1.0)
        return output

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        semantic_feature: torch.Tensor,
        geo_semantic_feature: torch.Tensor,
        geo_reliability: torch.Tensor,
        semantic_source: Sequence[str],
        geo_available: torch.Tensor,
        **generate_kwargs,
    ) -> torch.Tensor:
        inputs_embeds = self.build_inputs_embeds(
            input_ids, semantic_feature, geo_semantic_feature, geo_reliability,
            semantic_source, geo_available,
            disable_visual_evidence=bool(generate_kwargs.pop("disable_visual_evidence", False)),
            disable_geo_evidence=bool(generate_kwargs.pop("disable_geo_evidence", False)),
        )
        output = self.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **generate_kwargs,
        )
        # HF causal LMs generally return generated continuation only when
        # generation starts from inputs_embeds. Keep this contract explicit.
        return output


def add_special_tokens(tokenizer) -> dict:
    """Register semantic evidence placeholders and return their token IDs."""
    from .connector import TYPE_FUSED  # noqa: F401 (keep the package-level import available)
    from forestllava.stage4_language.data.prompt_builder import FUSED_TOKEN, GEO_TOKEN  # type: ignore

    tokenizer.add_special_tokens({"additional_special_tokens": [FUSED_TOKEN, GEO_TOKEN]})
    return {
        "fused_token_id": tokenizer.convert_tokens_to_ids(FUSED_TOKEN),
        "geo_token_id": tokenizer.convert_tokens_to_ids(GEO_TOKEN),
    }


def build_forestllava(config: dict):
    """Load the configured language-model backbone and construct Forest-LLaVA."""
    import torch as _torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_only = bool(config.get("local_files_only", True))
    tokenizer = AutoTokenizer.from_pretrained(
        config["llm_base"], use_fast=False, local_files_only=local_only
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = _torch.bfloat16 if config.get("bf16", True) else _torch.float16
    language_model = AutoModelForCausalLM.from_pretrained(
        config["llm_base"], torch_dtype=dtype, low_cpu_mem_usage=True,
        local_files_only=local_only,
    )
    adapter = config.get("remote_sensing_adapter_init")
    if adapter:
        from peft import PeftModel

        language_model = PeftModel.from_pretrained(
            language_model, adapter, is_trainable=False, local_files_only=local_only
        )
        language_model = language_model.merge_and_unload()
    ids = add_special_tokens(tokenizer)
    language_model.resize_token_embeddings(len(tokenizer))
    model = ForestLLaVA(
        language_model,
        fused_token_id=ids["fused_token_id"],
        geo_token_id=ids["geo_token_id"],
        semantic_dim=int(config.get("semantic_dim", 512)),
        connector_dropout=float(config.get("connector_dropout", 0.0)),
        connector_hidden_dim=int(config.get("connector_hidden_dim", 1024)),
    )
    return model, tokenizer
