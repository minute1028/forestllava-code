"""Stage 4.1: connector warm-up.

Freeze the visual encoders, fusion model, semantic projections, Geo encoder, and language model. Train the evidence projections and type embeddings with causal language-model loss on assistant responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from forestllava.stage4_language.data.instruction_dataset import (  # noqa: E402
    ForestLLaVACollator,
    ForestLLaVAInferenceCollator,
    check_inference_sequence_lengths,
    check_training_sequence_lengths,
)
from forestllava.stage4_language.data.semantic_cache import SemanticEvidenceCache  # noqa: E402
from forestllava.stage4_language.evaluation.eval_forestllava import generate_predictions  # noqa: E402
from forestllava.stage4_language.training._common import (  # noqa: E402
    build_dataset,
    build_preserve_recover_sampler,
    build_model_and_tokenizer,
    load_config,
    move_batch,
    build_cosine_scheduler,
    snapshot_run_config,
    seed_everything,
    stratified_validation_subset,
    write_training_summary,
    write_run_manifest,
    rerank_selection_key,
    connector_rerank_declined,
    validation_rerank_metrics,
)


def _epoch(model, loader, device, optimizer=None, scheduler=None, grad_accum_steps: int = 1) -> float:
    training = optimizer is not None
    model.train(training)
    if training:
        # The frozen language backbone is a deterministic teacher during
        # connector warm-up; only connector dropout (configured separately)
        # may be active.
        model.language_model.eval()
        model.connector.train()
    total, steps = 0.0, 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    for step, raw in enumerate(loader, start=1):
        batch = move_batch(raw, device)
        out = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            semantic_feature=batch["semantic_feature"], geo_semantic_feature=batch["geo_semantic_feature"],
            geo_reliability=batch["geo_reliability"], semantic_source=batch["semantic_source"],
            geo_available=batch["geo_available"], labels=batch["labels"],
            loss_weights=batch["loss_weights"],
        )
        loss = out.loss
        if training:
            (loss / grad_accum_steps).backward()
            if step % grad_accum_steps == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


@torch.no_grad()
def _validation_rerank(model, tokenizer, dataset, cache, device, decoding) -> dict[str, float]:
    old_use_cache = getattr(model.language_model.config, "use_cache", None)
    if old_use_cache is not None:
        model.language_model.config.use_cache = True
    predictions = generate_predictions(model, tokenizer, dataset, device, decoding)
    if old_use_cache is not None:
        model.language_model.config.use_cache = old_use_cache
    return validation_rerank_metrics(predictions, dataset, cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--train_instructions", required=True)
    parser.add_argument("--val_instructions", required=True)
    parser.add_argument("--val_queries", required=True, help="Label-free Validation queries for checkpoint selection")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer = build_model_and_tokenizer(config)
    model.freeze_for_connector_warmup()
    warmup_cfg = config.get("connector_warmup", {})
    if bool(warmup_cfg.get("gradient_checkpointing", True)):
        model.language_model.gradient_checkpointing_enable()
        if hasattr(model.language_model, "enable_input_require_grads"):
            model.language_model.enable_input_require_grads()
        model.language_model.config.use_cache = False
    model.to(device)

    top_k = int(config.get("top_k", 10))
    max_length = int(config.get("max_length", 768))
    collate = ForestLLaVACollator(
        tokenizer, max_length=max_length,
        decision_token_weight=float(warmup_cfg.get("decision_token_weight", 2.0)),
        scene_token_weight=float(warmup_cfg.get("scene_token_weight", 1.5)),
        knowledge_token_weight=float(warmup_cfg.get("knowledge_token_weight", 1.0)),
        answer_mode="full",
    )
    train_ds = build_dataset(args.train_instructions, config["train_cache"], top_k)
    val_ds = build_dataset(args.val_instructions, config["val_cache"], top_k)
    val_query_ds = build_dataset(args.val_queries, config["val_cache"], top_k)
    val_cache = SemanticEvidenceCache.load(config["val_cache"])
    selection_samples = int(config.get("selection_validation_samples", 1000))
    val_query_ds = stratified_validation_subset(val_query_ds, val_cache, selection_samples, seed)
    sequence_checks = [
        check_training_sequence_lengths(train_ds, collate, "connector_train"),
        check_training_sequence_lengths(val_ds, collate, "connector_validation"),
        check_inference_sequence_lengths(
            val_query_ds,
            ForestLLaVAInferenceCollator(tokenizer, max_length=max_length),
            "connector_validation_queries",
        ),
    ]
    for report in sequence_checks:
        print(f"sequence length check passed: {json.dumps(report, sort_keys=True)}")
    batch_size = int(config.get("connector_warmup", {}).get("batch_size", 8))
    grad_accum_steps = int(config.get("connector_warmup", {}).get("gradient_accumulation_steps", 1))
    sampler = build_preserve_recover_sampler(train_ds, seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    lr = float(warmup_cfg.get("projector_lr", 5e-4))
    epochs = int(warmup_cfg.get("epochs", 3))
    stop_on_rerank_drop = bool(warmup_cfg.get("stop_on_first_rerank_drop", True))
    rerank_drop_tolerance = float(warmup_cfg.get("rerank_drop_tolerance_pp", 1e-8))
    trainable = [p for p in model.connector.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=lr, weight_decay=float(warmup_cfg.get("weight_decay", 0.01)))

    run_dir = Path(config.get("output_experiment_dir", "outputs/experiments/stage4/forestllava")) / "connector_warmup"
    ckpt_dir = Path(config.get("output_checkpoint_dir", "outputs/checkpoints/stage4")) / "connector_warmup"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scheduler, total_updates = build_cosine_scheduler(
        optimizer, len(train_loader), epochs, grad_accum_steps, float(warmup_cfg.get("warmup_ratio", 0.03))
    )
    snapshot_run_config(run_dir, args.config, config)

    best_key, best_metrics, best_loss, previous_rerank, history = None, {}, float("inf"), None, []
    for epoch in range(1, epochs + 1):
        train_loss = _epoch(model, train_loader, device, optimizer, scheduler, grad_accum_steps)
        with torch.no_grad():
            val_loss = _epoch(model, val_loader, device, optimizer=None)
        val_metrics = _validation_rerank(
            model, tokenizer, val_query_ds, val_cache, device,
            config.get("selection_decoding", config.get("decoding", {})),
        )
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_rerank": val_metrics,
        })
        print(
            f"[warmup E{epoch}] train={train_loss:.4f} val={val_loss:.4f} "
            f"rerank={val_metrics['llm_reranked_top1']:.4f} "
            f"net={val_metrics['net_gain']:+.4f} damage={val_metrics['damage_rate']:.4f}"
        )
        key = rerank_selection_key(val_metrics, val_loss)
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_metrics, best_loss = key, val_metrics, val_loss
            torch.save({
                "connector": model.connector.state_dict(), "epoch": epoch,
                "val_loss": val_loss, "val_rerank": val_metrics,
            },
                       ckpt_dir / "connector.pth")
        current_rerank = float(val_metrics["llm_reranked_top1"])
        declined = connector_rerank_declined(previous_rerank, current_rerank, rerank_drop_tolerance)
        previous_rerank = current_rerank
        if stop_on_rerank_drop and declined:
            print("connector early stop: Validation reranked Top-1 declined from the previous epoch")
            break

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    (run_dir / "metrics.json").write_text(json.dumps({
        "best_val_rerank": best_metrics, "best_val_loss": best_loss, "history": history,
    }, indent=2), encoding="utf-8")
    write_training_summary(run_dir, "connector warm-up", best_loss, history, trainable_count)
    write_run_manifest(run_dir, config, {
        "stage": "connector_warmup", "selection_metric": "validation_reranked_top1",
        "best_val_rerank": best_metrics, "best_val_loss": best_loss,
        "trainable_parameters": trainable_count, "optimizer_updates": total_updates,
        "selection_validation_samples": len(val_query_ds),
    })
    print(
        f"connector warmup done, best val rerank={best_metrics.get('llm_reranked_top1', -1):.4f}, "
        f"val loss={best_loss:.4f}, saved to {ckpt_dir/'connector.pth'}"
    )


if __name__ == "__main__":
    main()
