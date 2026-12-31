"""Instruction dataset and collator for Forest-LLaVA fine-tuning.

The dataset pairs instruction records with frozen semantic caches. The collator tokenizes prompts and applies loss only to assistant responses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import torch
from torch.utils.data import Dataset

from forestllava.stage4_language.data.prompt_builder import Candidate, build_internal_evidence, system_prompt_for_task
from forestllava.stage4_language.data.semantic_cache import SemanticEvidenceCache

IGNORE_INDEX = -100


def resolve_candidates(
    logits_row: torch.Tensor,
    species_names: Sequence[str],
    taxonomy: Mapping[str, Mapping[str, str]],
    top_k: int,
) -> List[Candidate]:
    """Resolve ordered Top-K candidates for one sample from model logits."""
    probs = torch.softmax(logits_row.float(), dim=-1)
    order = logits_row.float().topk(min(top_k, logits_row.numel())).indices.tolist()
    candidates: List[Candidate] = []
    for idx in order:
        name = species_names[idx]
        tax = taxonomy.get(name, {})
        candidates.append(
            Candidate(
                species=name,
                score=float(probs[idx]),
                genus=tax.get("genus", ""),
                family=tax.get("family", ""),
                life_form=tax.get("life_form", ""),
            )
        )
    return candidates


@dataclass
class InstructionRecord:
    sample_id: str
    task_type: str
    semantic_source: str  # Semantic evidence source used for the main token.
    user_question: str
    assistant_target: str = ""
    evaluation_image_description: str = ""
    frontend_benchmark_top1: float = 0.0

    @classmethod
    def from_json(cls, obj: Mapping[str, object]) -> "InstructionRecord":
        return cls(
            sample_id=str(obj["sample_id"]),
            task_type=str(obj["task_type"]),
            semantic_source=str(obj.get("semantic_source", "fused")),
            user_question=str(obj["user_question"]),
            assistant_target=str(obj.get("assistant_target", "")),
            evaluation_image_description=str(obj.get("evaluation_image_description", "")),
            frontend_benchmark_top1=float(obj.get("frontend_benchmark_top1") or 0.0),
        )


class ForestLLaVAInstructionDataset(Dataset):
    """Read instruction JSONL and semantic caches into tokenization-ready sample dictionaries."""

    def __init__(
        self,
        instruction_path: str,
        cache: SemanticEvidenceCache,
        top_k: int = 10,
    ) -> None:
        self.records = [
            InstructionRecord.from_json(json.loads(line))
            for line in Path(instruction_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.cache = cache
        self.cache.assert_semantic_fusion_contract()
        self.top_k = int(top_k)
        self.id_to_index = {str(sid): i for i, sid in enumerate(cache.data["sample_ids"])}
        meta = cache.metadata
        self.species_names: List[str] = list(meta.get("species_names") or self._names_from_index(cache.species_index))
        self.taxonomy: Mapping[str, Mapping[str, str]] = meta.get("species_taxonomy", {})
        self.geo_available_all = cache.geo_available()
        self.geo_reliability_all = cache.geo_reliability()

    @staticmethod
    def _names_from_index(species_index: Mapping[str, int]) -> List[str]:
        names = [None] * len(species_index)
        for name, idx in species_index.items():
            names[int(idx)] = name
        return names

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        row = self.id_to_index[record.sample_id]
        candidates = resolve_candidates(
            self.cache.data["fused_logits"][row], self.species_names, self.taxonomy, self.top_k
        )
        modalities = str(self.cache.data["available_modalities"][row])
        if record.semantic_source != "fused":
            raise RuntimeError(
                f"Forest-LLaVA requires semantic_source='fused', got {record.semantic_source!r}; "
                "the main token must come from fused_semantic_features"
            )
        semantic_feature = self.cache.data["fused_semantic_features"][row]
        return {
            "sample_id": record.sample_id,
            "task_type": record.task_type,
            "system": system_prompt_for_task(record.task_type),
            "internal_evidence": build_internal_evidence(
                modalities, candidates, self.top_k, record.frontend_benchmark_top1
            ),
            "user": record.user_question,
            "assistant_target": record.assistant_target,
            "semantic_feature": semantic_feature.float(),
            "geo_semantic_feature": self.cache.data["geo_semantic_features"][row].float(),
            "geo_reliability": self.geo_reliability_all[row].float(),
            "geo_available": bool(self.geo_available_all[row]),
            "semantic_source": record.semantic_source,
        }


@dataclass
class ForestLLaVACollator:
    """Tokenize sample dictionaries and mask non-assistant tokens from the training loss."""

    tokenizer: object
    max_length: int = 768
    decision_token_weight: float = 2.0
    scene_token_weight: float = 1.5
    knowledge_token_weight: float = 1.0
    answer_mode: str = "full"

    def _encode(self, text: str, add_bos: bool = False) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=add_bos)

    def _prompt_ids(self, item: Mapping[str, object]) -> List[int]:
        system = f"{item['system']}\n\n{item['internal_evidence']}"
        if hasattr(self.tokenizer, "apply_chat_template"):
            return list(self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": str(item["user"])},
                ],
                tokenize=True,
                add_generation_prompt=True,
            ))
        prompt = f"{system}\n\nUser:\n{item['user']}\n\nAssistant:\n"
        return self._encode(prompt, add_bos=True)

    def _answer_ids_and_weights(self, answer: str) -> tuple[List[int], List[float]]:
        """Tokenize answer fields and emphasize candidate choice/species supervision."""
        ids: List[int] = []
        weights: List[float] = []
        lines = answer.splitlines(keepends=True) or [answer]
        if self.answer_mode != "full":
            raise ValueError(f"Unsupported answer_mode={self.answer_mode!r}")
        for line in lines:
            line_ids = self._encode(line, add_bos=False)
            is_decision = line.startswith("Choice:") or line.startswith("Species:")
            is_scene = line.startswith("Image description:")
            weight = (
                self.decision_token_weight if is_decision
                else self.scene_token_weight if is_scene
                else self.knowledge_token_weight
            )
            ids.extend(line_ids)
            weights.extend([weight] * len(line_ids))
        return ids, weights

    def __call__(self, batch: Sequence[Mapping[str, object]]) -> Dict[str, object]:
        input_ids_list, labels_list, loss_weights_list = [], [], []
        semantic_features, geo_features, geo_reliabilities = [], [], []
        semantic_source, geo_available = [], []
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        for item in batch:
            answer = str(item["assistant_target"])
            prompt_ids = self._prompt_ids(item)
            answer_ids, answer_weights = self._answer_ids_and_weights(answer)
            if eos_id is not None:
                answer_ids = answer_ids + [eos_id]
                answer_weights = answer_weights + [self.knowledge_token_weight]
            if len(answer_ids) >= self.max_length:
                raise ValueError(
                    f"Assistant target uses {len(answer_ids)} tokens, exceeding max_length={self.max_length}"
                )
            prompt_budget = self.max_length - len(answer_ids)
            if len(prompt_ids) > prompt_budget:
                raise ValueError(
                    f"Prompt uses {len(prompt_ids)} tokens but only {prompt_budget} are available "
                    f"after reserving the Assistant target; increase max_length or shorten evidence"
                )
            input_ids = prompt_ids + answer_ids
            labels = [IGNORE_INDEX] * len(prompt_ids) + list(answer_ids)
            loss_weights = [0.0] * len(prompt_ids) + answer_weights
            if not any(label != IGNORE_INDEX for label in labels):
                raise RuntimeError("SFT sample has no supervised Assistant tokens")

            input_ids_list.append(torch.tensor(input_ids, dtype=torch.long))
            labels_list.append(torch.tensor(labels, dtype=torch.long))
            loss_weights_list.append(torch.tensor(loss_weights, dtype=torch.float32))
            semantic_features.append(item["semantic_feature"])
            geo_features.append(item["geo_semantic_feature"])
            geo_reliabilities.append(item["geo_reliability"].reshape(1))
            semantic_source.append(str(item["semantic_source"]))
            geo_available.append(bool(item["geo_available"]))

        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0
        max_len = max(seq.size(0) for seq in input_ids_list)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), IGNORE_INDEX, dtype=torch.long)
        loss_weights = torch.zeros((len(batch), max_len), dtype=torch.float32)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, (ids, labs, weights) in enumerate(zip(input_ids_list, labels_list, loss_weights_list)):
            input_ids[i, : ids.size(0)] = ids
            labels[i, : labs.size(0)] = labs
            loss_weights[i, : weights.size(0)] = weights
            attention_mask[i, : ids.size(0)] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "loss_weights": loss_weights,
            "semantic_feature": torch.stack(semantic_features),
            "geo_semantic_feature": torch.stack(geo_features),
            "geo_reliability": torch.stack(geo_reliabilities),
            "semantic_source": semantic_source,
            "geo_available": torch.tensor(geo_available, dtype=torch.bool),
        }


@dataclass
class ForestLLaVAInferenceCollator:
    """Tokenize System/Evidence/User only; never append an Assistant target."""

    tokenizer: object
    max_length: int = 768

    def _encode(self, text: str, add_bos: bool = False) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=add_bos)

    def _prompt_ids(self, item: Mapping[str, object]) -> List[int]:
        system = f"{item['system']}\n\n{item['internal_evidence']}"
        if hasattr(self.tokenizer, "apply_chat_template"):
            return list(self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": str(item["user"])},
                ],
                tokenize=True,
                add_generation_prompt=True,
            ))
        prompt = f"{system}\n\nUser:\n{item['user']}\n\nAssistant:\n"
        return self._encode(prompt, add_bos=True)

    def __call__(self, batch: Sequence[Mapping[str, object]]) -> Dict[str, object]:
        input_ids_list = []
        semantic_features, geo_features, geo_reliabilities = [], [], []
        semantic_source, geo_available, sample_ids = [], [], []
        for item in batch:
            ids = self._prompt_ids(item)
            if len(ids) > self.max_length:
                raise ValueError(
                    f"Inference prompt uses {len(ids)} tokens, exceeding max_length={self.max_length}; "
                    "do not silently truncate semantic placeholders or candidates"
                )
            input_ids_list.append(torch.tensor(ids, dtype=torch.long))
            semantic_features.append(item["semantic_feature"])
            geo_features.append(item["geo_semantic_feature"])
            geo_reliabilities.append(item["geo_reliability"].reshape(1))
            semantic_source.append(str(item["semantic_source"]))
            geo_available.append(bool(item["geo_available"]))
            sample_ids.append(str(item.get("sample_id", "")))

        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0
        max_len = max(seq.size(0) for seq in input_ids_list)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, ids in enumerate(input_ids_list):
            # Decoder-only batched generation requires left padding.
            input_ids[i, -ids.size(0):] = ids
            attention_mask[i, -ids.size(0):] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "semantic_feature": torch.stack(semantic_features),
            "geo_semantic_feature": torch.stack(geo_features),
            "geo_reliability": torch.stack(geo_reliabilities),
            "semantic_source": semantic_source,
            "geo_available": torch.tensor(geo_available, dtype=torch.bool),
            "sample_ids": sample_ids,
        }


def check_training_sequence_lengths(
    dataset: Dataset,
    collator: ForestLLaVACollator,
    split_name: str,
) -> Dict[str, object]:
    """Tokenize every SFT sample before training and fail once with actionable overflow details."""
    maximum = {"total_tokens": 0, "prompt_tokens": 0, "answer_tokens": 0, "sample_id": ""}
    overflow: List[Dict[str, object]] = []
    eos_tokens = int(getattr(collator.tokenizer, "eos_token_id", None) is not None)
    for index in range(len(dataset)):
        item = dataset[index]
        prompt_tokens = len(collator._prompt_ids(item))
        answer_tokens = len(collator._answer_ids_and_weights(str(item["assistant_target"]))[0]) + eos_tokens
        total_tokens = prompt_tokens + answer_tokens
        sample_id = str(item.get("sample_id", index))
        if total_tokens > int(maximum["total_tokens"]):
            maximum = {
                "total_tokens": total_tokens,
                "prompt_tokens": prompt_tokens,
                "answer_tokens": answer_tokens,
                "sample_id": sample_id,
            }
        if total_tokens > collator.max_length:
            overflow.append({
                "sample_id": sample_id,
                "total_tokens": total_tokens,
                "prompt_tokens": prompt_tokens,
                "answer_tokens": answer_tokens,
            })
    if overflow:
        raise ValueError(
            f"{split_name} has {len(overflow)} sequences exceeding max_length={collator.max_length}; "
            f"largest={maximum}; first_overflows={overflow[:5]}"
        )
    return {"split": split_name, "samples": len(dataset), "max_length": collator.max_length, **maximum}


def check_inference_sequence_lengths(
    dataset: Dataset,
    collator: ForestLLaVAInferenceCollator,
    split_name: str,
) -> Dict[str, object]:
    """Verify every label-free prompt fits without truncating evidence tokens or candidates."""
    maximum = {"prompt_tokens": 0, "sample_id": ""}
    overflow: List[Dict[str, object]] = []
    for index in range(len(dataset)):
        item = dataset[index]
        prompt_tokens = len(collator._prompt_ids(item))
        sample_id = str(item.get("sample_id", index))
        if prompt_tokens > int(maximum["prompt_tokens"]):
            maximum = {"prompt_tokens": prompt_tokens, "sample_id": sample_id}
        if prompt_tokens > collator.max_length:
            overflow.append({"sample_id": sample_id, "prompt_tokens": prompt_tokens})
    if overflow:
        raise ValueError(
            f"{split_name} has {len(overflow)} prompts exceeding max_length={collator.max_length}; "
            f"largest={maximum}; first_overflows={overflow[:5]}"
        )
    return {"split": split_name, "samples": len(dataset), "max_length": collator.max_length, **maximum}
