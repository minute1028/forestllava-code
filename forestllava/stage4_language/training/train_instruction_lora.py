"""Stage 4.2: instruction LoRA fine-tuning.

Freeze the visual front end and connector. Train LoRA adapters on the language model and select a checkpoint using validation generation."""

from __future__ import annotations

import argparse
import json
import math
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
    passes_preservation_gate,
    validation_rerank_metrics,
)


def _inject_lora(language_model, lora_cfg):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=int(lora_cfg.get("lora_r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])),
    )
    return get_peft_model(language_model, config)


def _run_epoch(model, loader, device, optimizer=None, scheduler=None, grad_accum_steps: int = 1) -> float:
    training = optimizer is not None
    model.train(training)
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


def _train_epoch_with_validation_checks(
    model,
    loader,
    device,
    optimizer,
    scheduler,
    grad_accum_steps: int,
    checks_per_epoch: int,
    on_check,
) -> float:
    """Train one epoch and validate at evenly spaced optimizer updates."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, batches, updates = 0.0, 0, 0
    total_updates = max(1, math.ceil(len(loader) / max(grad_accum_steps, 1)))
    check_updates = validation_check_updates(total_updates, checks_per_epoch)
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
        (loss / grad_accum_steps).backward()
        total_loss += float(loss.detach())
        batches += 1
        if step % grad_accum_steps == 0 or step == len(loader):
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if updates in check_updates:
                on_check(updates, total_updates, total_loss / max(batches, 1))
                model.train()
    return total_loss / max(batches, 1)


def validation_check_updates(total_updates: int, checks_per_epoch: int) -> set[int]:
    """Return deterministic, evenly spaced in-epoch Validation update indices."""
    if total_updates < 1 or checks_per_epoch < 1:
        raise ValueError("total_updates and checks_per_epoch must be positive")
    return {
        max(1, math.ceil(total_updates * fraction / checks_per_epoch))
        for fraction in range(1, checks_per_epoch + 1)
    }


@torch.no_grad()
def _validation_rerank(model, tokenizer, dataset, cache, device, decoding) -> dict[str, float]:
    """Run the same label-free generation path used by formal inference."""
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
    parser.add_argument("--val_queries", required=True, help="Label-free Validation queries for checkpoint selection")
    parser.add_argument("--connector_checkpoint", required=True, help="warm-up 阶段 connector.pth")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer = build_model_and_tokenizer(config)
    # Load the warm-up connector weights.
    state = torch.load(args.connector_checkpoint, map_location="cpu", weights_only=False)
    model.connector.load_state_dict(state["connector"], strict=True)
    # Freeze the front end and base language model, then attach LoRA adapters.
    for parameter in model.language_model.parameters():
        parameter.requires_grad_(False)
    lora_cfg = config.get("instruction_lora", {})
    model.language_model = _inject_lora(model.language_model, lora_cfg)
    if bool(lora_cfg.get("gradient_checkpointing", True)):
        model.language_model.gradient_checkpointing_enable()
        if hasattr(model.language_model, "enable_input_require_grads"):
            model.language_model.enable_input_require_grads()
        model.language_model.config.use_cache = False
    # Preserve the evidence mapping selected during warm-up. LoRA only adapts
    # language-side use of that fixed evidence and answer formatting.
    model.set_connector_trainable(bool(lora_cfg.get("train_connector", False)))
    model.to(device)

    top_k = int(config.get("top_k", 10))
    max_length = int(config.get("max_length", 768))
    collate = ForestLLaVACollator(
        tokenizer, max_length=max_length,
        decision_token_weight=float(lora_cfg.get("decision_token_weight", 2.0)),
        scene_token_weight=float(lora_cfg.get("scene_token_weight", 1.5)),
        knowledge_token_weight=float(lora_cfg.get("knowledge_token_weight", 1.0)),
    )
    train_ds = build_dataset(args.train_instructions, config["train_cache"], top_k)
    val_query_ds = build_dataset(args.val_queries, config["val_cache"], top_k)
    val_cache = SemanticEvidenceCache.load(config["val_cache"])
    selection_samples = int(config.get("selection_validation_samples", 1000))
    val_query_ds = stratified_validation_subset(val_query_ds, val_cache, selection_samples, seed)
    sequence_checks = [
        check_training_sequence_lengths(train_ds, collate, "lora_train"),
        check_inference_sequence_lengths(
            val_query_ds,
            ForestLLaVAInferenceCollator(tokenizer, max_length=max_length),
            "lora_validation_queries",
        ),
    ]
    for report in sequence_checks:
        print(f"sequence length check passed: {json.dumps(report, sort_keys=True)}")
    batch_size = int(lora_cfg.get("batch_size", 8))
    grad_accum_steps = int(lora_cfg.get("gradient_accumulation_steps", 1))
    sampler = build_preserve_recover_sampler(train_ds, seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate
    )
    llm_lr = float(lora_cfg.get("llm_lora_lr", 2e-5))
    epochs = int(lora_cfg.get("epochs", 3))
    checks_per_epoch = max(1, int(lora_cfg.get("validation_checks_per_epoch", 4)))
    param_groups = [{"params": [p for p in model.language_model.parameters() if p.requires_grad], "lr": llm_lr}]
    connector_params = [p for p in model.connector.parameters() if p.requires_grad]
    if connector_params:
        param_groups.append({"params": connector_params, "lr": float(lora_cfg.get("connector_lr", 1e-5))})
    optimizer = AdamW(param_groups, weight_decay=float(lora_cfg.get("weight_decay", 0.01)))

    run_dir = Path(config.get("output_experiment_dir", "outputs/experiments/stage4/forestllava")) / "instruction_lora"
    ckpt_dir = Path(config.get("output_checkpoint_dir", "outputs/checkpoints/stage4")) / "instruction_lora"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scheduler, total_updates = build_cosine_scheduler(
        optimizer, len(train_loader), epochs, grad_accum_steps, float(lora_cfg.get("warmup_ratio", 0.03))
    )
    snapshot_run_config(run_dir, args.config, config)

    best_key, best_metrics, best_loss, history = None, {}, float("inf"), []
    min_net_gain = float(lora_cfg.get("minimum_net_gain_pp", 0.0))
    max_damage = float(lora_cfg.get("maximum_damage_rate", 15.0))
    min_complete = float(lora_cfg.get("minimum_complete_response_rate", 95.0))
    min_reference_f1 = float(lora_cfg.get("minimum_description_reference_f1", 40.0))
    for epoch in range(1, epochs + 1):
        def validate_and_save(update: int, total_epoch_updates: int, running_loss: float) -> None:
            nonlocal best_key, best_metrics, best_loss
            val_metrics = _validation_rerank(
                model, tokenizer, val_query_ds, val_cache, device,
                config.get("selection_decoding", config.get("decoding", {})),
            )
            progress = update / max(total_epoch_updates, 1)
            record = {
                "epoch": epoch, "optimizer_update": update,
                "epoch_progress": progress, "running_train_loss": running_loss,
                "val_rerank": val_metrics,
            }
            history.append(record)
            print(
                f"[lora E{epoch} {progress:.0%}] train={running_loss:.4f} "
                f"rerank={val_metrics['llm_reranked_top1']:.4f} "
                f"net={val_metrics['net_gain']:+.4f} damage={val_metrics['damage_rate']:.4f}"
            )
            key = rerank_selection_key(val_metrics, running_loss)
            eligible = passes_preservation_gate(
                val_metrics, min_net_gain, max_damage, min_complete, min_reference_f1
            )
            if eligible and (best_key is None or key > best_key):
                best_key, best_metrics, best_loss = key, val_metrics, running_loss
                model.language_model.save_pretrained(str(ckpt_dir / "lora_adapter"))
                torch.save({
                    "connector": model.connector.state_dict(), "epoch": epoch,
                    "optimizer_update": update, "epoch_progress": progress,
                    "val_rerank": val_metrics, "selection_loss": running_loss,
                }, ckpt_dir / "connector.pth")

        _train_epoch_with_validation_checks(
            model, train_loader, device, optimizer, scheduler, grad_accum_steps,
            checks_per_epoch, validate_and_save,
        )

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    (run_dir / "metrics.json").write_text(json.dumps({
        "eligible": best_key is not None,
        "preservation_gate": {
            "minimum_net_gain_pp": min_net_gain,
            "maximum_damage_rate": max_damage,
        },
        "best_val_rerank": best_metrics, "best_selection_loss": best_loss, "history": history,
    }, indent=2), encoding="utf-8")
    write_training_summary(
        run_dir,
        "instruction LoRA",
        best_loss,
        history,
        trainable_count,
        loss_label="Running train loss at selected checkpoint",
    )
    write_run_manifest(run_dir, config, {
        "stage": "instruction_lora", "selection_metric": "validation_reranked_top1",
        "eligible": best_key is not None,
        "best_val_rerank": best_metrics, "best_selection_loss": best_loss,
        "trainable_parameters": trainable_count, "optimizer_updates": total_updates,
        "validation_checks_per_epoch": checks_per_epoch,
        "selection_validation_samples": len(val_query_ds),
    })
    if best_key is None:
        print(
            "instruction LoRA rejected: no epoch passed the Validation preservation gate; "
            "the managed pipeline must reject the run without evaluating Test"
        )
        raise SystemExit(3)
    print(
        f"instruction LoRA done, best val rerank={best_metrics.get('llm_reranked_top1', -1):.4f}, "
        f"selection loss={best_loss:.4f}, adapter saved to {ckpt_dir/'lora_adapter'}"
    )


if __name__ == "__main__":
    main()
