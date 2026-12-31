"""Generate label-free Forest-LLaVA predictions from a fixed checkpoint."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from forestllava.stage4_language.data.instruction_dataset import ForestLLaVAInstructionDataset
from forestllava.stage4_language.data.semantic_cache import SemanticEvidenceCache
from forestllava.stage4_language.evaluation.eval_forestllava import generate_predictions
from forestllava.stage4_language.training._common import build_model_and_tokenizer, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--queries", required=True, help="Label-free query JSONL")
    parser.add_argument("--test_cache", required=True)
    parser.add_argument("--connector_checkpoint", required=True)
    parser.add_argument("--lora_adapter", default="", help="Optional LoRA adapter; empty means connector-only")
    parser.add_argument(
        "--evidence_ablation",
        choices=["full", "topk_only", "vision_topk", "geo_topk"],
        default="full",
        help="Inference-time evidence-input ablation; no retraining",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = build_model_and_tokenizer(config)

    connector_state = torch.load(args.connector_checkpoint, map_location="cpu", weights_only=False)
    model.connector.load_state_dict(connector_state["connector"], strict=True)
    if args.lora_adapter:
        from peft import PeftModel

        model.language_model = PeftModel.from_pretrained(
            model.language_model,
            args.lora_adapter,
            is_trainable=False,
            local_files_only=bool(config.get("local_files_only", True)),
        )
    if hasattr(model.language_model.config, "use_cache"):
        model.language_model.config.use_cache = True
    model.to(device).eval()

    cache = SemanticEvidenceCache.load(args.test_cache)
    dataset = ForestLLaVAInstructionDataset(
        args.queries, cache, top_k=int(config.get("top_k", 10))
    )
    decoding = copy.deepcopy(config.get("decoding", {}) or {})
    if args.max_new_tokens is not None:
        if args.max_new_tokens <= 0:
            raise ValueError("--max_new_tokens must be positive")
        decoding["max_new_tokens"] = args.max_new_tokens
    if args.batch_size is not None:
        if args.batch_size <= 0:
            raise ValueError("--batch_size must be positive")
        decoding["batch_size"] = args.batch_size
    predictions = generate_predictions(
        model, tokenizer, dataset, device, decoding,
        evidence_ablation=args.evidence_ablation,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"_metadata": {
            "evidence_ablation": args.evidence_ablation,
            "max_new_tokens": int(decoding.get("max_new_tokens", 160)),
            "batch_size": int(decoding.get("batch_size", 1)),
        }}, ensure_ascii=False) + "\n")
        for prediction in predictions:
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    print(f"wrote {len(predictions)} label-free predictions -> {output}")


if __name__ == "__main__":
    main()
