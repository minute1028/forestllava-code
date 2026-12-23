"""Evaluation metrics and generation helpers for Forest-LLaVA."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import torch

from forest_llava.data.prompt_builder import parse_response  # noqa: E402
from forest_llava.data.semantic_cache import SemanticEvidenceCache  # noqa: E402


def token_f1(prediction: str, reference: str) -> float:
    """Bag-of-token F1 for controlled scene/profile descriptions."""
    from collections import Counter

    pred = Counter(re.findall(r"[a-z0-9]+", prediction.lower()))
    ref = Counter(re.findall(r"[a-z0-9]+", reference.lower()))
    overlap = sum((pred & ref).values())
    precision = overlap / max(sum(pred.values()), 1)
    recall = overlap / max(sum(ref.values()), 1)
    return 200.0 * precision * recall / max(precision + recall, 1e-12)


@dataclass
class RerankSample:
    """One reranking example represented by taxonomy indices."""

    gt: int
    frontend_topk: Sequence[int]  # Ordered Top-K candidate indices from the front end.
    llm_choice: int               # Final class index selected by the language model; -1 means outside the candidate set.


def compute_reranking_metrics(samples: Sequence[RerankSample], top_k: int = 10) -> Dict[str, float]:
    """Compute the reranking metrics for a batch of examples."""
    n = len(samples)
    if n == 0:
        return {}
    frontend_correct = 0
    oracle_hit = 0
    reranked_correct = 0
    candidate_miss = 0
    recoverable_total = 0
    recoverable_hit = 0
    damage_total = 0
    damage_hit = 0
    for s in samples:
        topk = list(s.frontend_topk[:top_k])
        front_top1 = topk[0] if topk else -1
        gt_in_topk = s.gt in topk
        front_ok = front_top1 == s.gt
        llm_ok = s.llm_choice == s.gt
        frontend_correct += int(front_ok)
        oracle_hit += int(gt_in_topk)
        reranked_correct += int(llm_ok)
        candidate_miss += int(not gt_in_topk)
        # Recoverable cases: the front-end Top-1 is wrong, but the target is in Top-K.
        if (not front_ok) and gt_in_topk:
            recoverable_total += 1
            recoverable_hit += int(llm_ok)
        # Damaged cases: the front-end Top-1 is correct but is changed to an incorrect class.
        if front_ok:
            damage_total += 1
            damage_hit += int(not llm_ok)
    return {
        "frontend_top1": 100.0 * frontend_correct / n,
        "frontend_topk_oracle": 100.0 * oracle_hit / n,
        "llm_reranked_top1": 100.0 * reranked_correct / n,
        "recoverable_set_accuracy": 100.0 * recoverable_hit / max(recoverable_total, 1),
        "damage_rate": 100.0 * damage_hit / max(damage_total, 1),
        "net_gain": 100.0 * (reranked_correct - frontend_correct) / n,
        "candidate_miss_rate": 100.0 * candidate_miss / n,
        "num_samples": n,
    }


def compute_hierarchy_metrics(
    pred_species_idx: Sequence[int],
    gt_species_idx: Sequence[int],
    hierarchy_maps: Mapping[str, torch.Tensor],
) -> Dict[str, float]:
    """Compute exact-match metrics for species, genus, family, and level 0."""
    pred = torch.tensor(list(pred_species_idx))
    gt = torch.tensor(list(gt_species_idx))
    valid = pred.ge(0)
    result: Dict[str, float] = {"species": 100.0 * float((pred.eq(gt) & valid).float().mean())}
    for level, key in (("genus", "species_to_genus"), ("family", "species_to_family"), ("level0", "species_to_level0")):
        mapping = hierarchy_maps[key].long()
        pred_level = torch.where(valid, mapping[pred.clamp(min=0)], torch.full_like(pred, -1))
        gt_level = mapping[gt]
        result[level] = 100.0 * float((pred_level.eq(gt_level) & valid).float().mean())
    # Fraction of species errors that remain within the correct genus.
    species_wrong = (~pred.eq(gt)) & valid
    if int(species_wrong.sum()) > 0:
        genus_map = hierarchy_maps["species_to_genus"].long()
        same_genus = genus_map[pred.clamp(min=0)].eq(genus_map[gt]) & species_wrong
        result["wrong_species_same_genus_rate"] = 100.0 * float(same_genus.sum()) / float(species_wrong.sum())
    return result


def species_name_to_index(name: str, species_index: Mapping[str, int]) -> int:
    """Map a predicted species name to its taxonomy index, returning -1 when it is unknown."""
    if not name:
        return -1
    lowered = {k.lower(): v for k, v in species_index.items()}
    return int(lowered.get(name.strip().lower(), -1))


def evaluate_description(parsed: Mapping[str, str], profile: Mapping[str, str]) -> Dict[str, int]:
    """Count verifiable and contradicted claims in a generated description."""
    checks = {"taxonomy_correct": 0, "taxonomy_total": 0, "contradiction": 0}
    for field, key in (("Genus", "genus"), ("Family", "family"), ("Life form", "life_form")):
        gold = str(profile.get(key, "")).strip().lower()
        if not gold:
            continue
        checks["taxonomy_total"] += 1
        pred = str(parsed.get(field, "")).strip().lower()
        if pred == gold:
            checks["taxonomy_correct"] += 1
        elif pred:
            checks["contradiction"] += 1
    return checks


def compute_response_quality(
    parsed_responses: Sequence[Mapping[str, str]],
    predicted_indices: Sequence[int],
    frontend_topk: Sequence[Sequence[int]],
    species_names: Sequence[str],
    profiles: Mapping[str, Mapping[str, str]],
    sample_ids: Optional[Sequence[str]] = None,
    scene_references: Optional[Mapping[str, str]] = None,
    selected_frontend_scores: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Aggregate format, constrained-set, taxonomy, and concise-description checks."""
    n = len(parsed_responses)
    if n == 0:
        return {}
    complete, constrained_violations, choice_consistent = 0, 0, 0
    taxonomy_correct, taxonomy_total, contradictions = 0, 0, 0
    image_present, image_length_ok, knowledge_present, knowledge_length_ok = 0, 0, 0, 0
    confidence_valid, frontend_score_present, frontend_benchmark_valid = 0, 0, 0
    frontend_score_consistent, scene_reference_f1, knowledge_reference_f1 = 0, 0.0, 0.0
    species_lookup = {name.strip().lower(): index for index, name in enumerate(species_names)}
    for row_index, (parsed, pred_idx, topk) in enumerate(zip(parsed_responses, predicted_indices, frontend_topk)):
        required = (
            "Choice", "Species", "Genus", "Family", "Life form", "Frontend score",
            "Frontend benchmark", "Confidence", "Image description", "Species knowledge",
        )
        complete += int(all(str(parsed.get(field, "")).strip() for field in required))
        constrained_violations += int(pred_idx < 0 or pred_idx not in topk)
        try:
            choice_rank = int(str(parsed.get("Choice", "")).strip())
        except ValueError:
            choice_rank = -1
        species_name = str(parsed.get("Species_scientific", "")).strip().lower()
        species_idx = int(species_lookup.get(species_name, -1))
        choice_consistent += int(
            1 <= choice_rank <= len(topk)
            and topk[choice_rank - 1] == pred_idx
            and species_idx == pred_idx
        )
        confidence = str(parsed.get("Confidence", "")).strip()
        match = __import__("re").fullmatch(r"(10|[1-9])/10", confidence)
        confidence_valid += int(match is not None)
        frontend_score_present += int(bool(__import__("re").fullmatch(
            r"(?:100(?:\.0+)?|\d{1,2}(?:\.\d+)?)%", str(parsed.get("Frontend score", "")).strip()
        )))
        frontend_benchmark_valid += int(bool(re.fullmatch(
            r"(?:100(?:\.0+)?|\d{1,2}(?:\.\d+)?)% Test Top-1",
            str(parsed.get("Frontend benchmark", "")).strip(),
        )))
        score_match = re.fullmatch(
            r"(100(?:\.0+)?|\d{1,2}(?:\.\d+)?)%", str(parsed.get("Frontend score", "")).strip()
        )
        if score_match and selected_frontend_scores is not None:
            frontend_score_consistent += int(
                abs(float(score_match.group(1)) - 100.0 * float(selected_frontend_scores[row_index])) <= 0.02
            )
        image_description = str(parsed.get("Image description", "")).strip()
        knowledge = str(parsed.get("Species knowledge", "")).strip()
        if image_description:
            image_present += 1
            image_length_ok += int(30 <= len(image_description.split()) <= 120)
        if knowledge:
            knowledge_present += 1
            knowledge_length_ok += int(25 <= len(knowledge.split()) <= 140)
        if sample_ids is not None and scene_references is not None:
            scene_reference_f1 += token_f1(
                image_description, str(scene_references.get(str(sample_ids[row_index]), ""))
            )
        if 0 <= pred_idx < len(species_names):
            predicted_profile = profiles.get(species_names[pred_idx], {})
            checks = evaluate_description(parsed, predicted_profile)
            taxonomy_correct += checks["taxonomy_correct"]
            taxonomy_total += checks["taxonomy_total"]
            contradictions += checks["contradiction"]
            knowledge_reference_f1 += token_f1(
                knowledge, str(predicted_profile.get("species_knowledge", ""))
            )
    return {
        "format_complete_rate": 100.0 * complete / n,
        "candidate_constraint_violation_rate": 100.0 * constrained_violations / n,
        "choice_species_consistency_rate": 100.0 * choice_consistent / n,
        "confidence_integer_1_10_rate": 100.0 * confidence_valid / n,
        "frontend_score_present_rate": 100.0 * frontend_score_present / n,
        "frontend_benchmark_valid_rate": 100.0 * frontend_benchmark_valid / n,
        "frontend_score_consistency_rate": 100.0 * frontend_score_consistent / n,
        "image_description_present_rate": 100.0 * image_present / n,
        "image_description_length_ok_rate": 100.0 * image_length_ok / n,
        "species_knowledge_present_rate": 100.0 * knowledge_present / n,
        "species_knowledge_length_ok_rate": 100.0 * knowledge_length_ok / n,
        "image_description_reference_token_f1": scene_reference_f1 / n,
        "species_knowledge_reference_token_f1": knowledge_reference_f1 / n,
        "predicted_species_taxonomy_field_accuracy": 100.0 * taxonomy_correct / max(taxonomy_total, 1),
        "predicted_species_taxonomy_contradictions": contradictions,
    }


@torch.no_grad()
def generate_predictions(model, tokenizer, dataset, device, decoding: Mapping[str, object],
                         evidence_ablation: str = "full") -> List[dict]:
    """Generate deterministic responses with a Forest-LLaVA model and tokenizer."""
    from forest_llava.data.instruction_dataset import ForestLLaVAInferenceCollator
    from torch.utils.data import DataLoader

    collate = ForestLLaVAInferenceCollator(tokenizer, max_length=int(decoding.get("max_length", 768)))
    predictions = []
    model.eval()
    loader = DataLoader(
        dataset, batch_size=int(decoding.get("batch_size", 1)), shuffle=False, collate_fn=collate
    )
    offset = 0
    for batch in loader:
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        if evidence_ablation not in {"full", "topk_only", "vision_topk", "geo_topk"}:
            raise ValueError(f"Unknown evidence ablation: {evidence_ablation}")
        generated = model.generate(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            semantic_feature=batch["semantic_feature"], geo_semantic_feature=batch["geo_semantic_feature"],
            geo_reliability=batch["geo_reliability"], semantic_source=batch["semantic_source"],
            geo_available=batch["geo_available"],
            do_sample=False, num_beams=1, max_new_tokens=int(decoding.get("max_new_tokens", 160)),
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
            disable_visual_evidence=evidence_ablation in {"topk_only", "geo_topk"},
            disable_geo_evidence=evidence_ablation in {"topk_only", "vision_topk"},
        )
        texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
        if len(texts) != len(batch["sample_ids"]):
            raise RuntimeError("Generation output batch size does not match input sample_ids")
        max_new_tokens = int(decoding.get("max_new_tokens", 160))
        eos_id = getattr(tokenizer, "eos_token_id", None)
        for local_index, (sample_id, text) in enumerate(zip(batch["sample_ids"], texts)):
            text = text.strip()
            token_row = generated[local_index].detach().cpu().tolist()
            eos_positions = [i for i, token_id in enumerate(token_row) if eos_id is not None and token_id == eos_id]
            generated_tokens = (eos_positions[0] + 1) if eos_positions else len(token_row)
            predictions.append({
                "index": offset + local_index,
                "sample_id": str(sample_id),
                "response": text,
                "parsed": parse_response(text),
                "_generation": {
                    "generated_tokens": int(generated_tokens),
                    "eos_reached": bool(eos_positions),
                    "hit_max_new_tokens": bool(not eos_positions and len(token_row) >= max_new_tokens),
                },
            })
        offset += len(texts)
    return predictions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="predictions.jsonl（含 parsed.Species_scientific）")
    parser.add_argument("--test_cache", required=True)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--species_profile_audit", default="")
    parser.add_argument("--queries", default="", help="Label-free queries carrying evaluation-only scene references")
    parser.add_argument("--output", default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cache = SemanticEvidenceCache.load(args.test_cache)
    species_index = cache.species_index
    labels = cache.data["species_labels"].long().tolist()
    fused_logits = cache.data["fused_logits"].float()
    topk_idx = fused_logits.topk(min(args.top_k, fused_logits.size(1)), dim=-1).indices.tolist()

    raw_preds = [json.loads(line) for line in Path(args.predictions).read_text(encoding="utf-8").splitlines() if line.strip()]
    metadata = next((row.get("_metadata", {}) for row in raw_preds if isinstance(row, dict) and "_metadata" in row), {})
    preds = [row for row in raw_preds if not (isinstance(row, dict) and "_metadata" in row)]
    prediction_ids = [str(p.get("sample_id", "")) for p in preds]
    if any(not sample_id for sample_id in prediction_ids):
        raise RuntimeError("Every prediction must contain a non-empty sample_id")
    if len(set(prediction_ids)) != len(prediction_ids):
        raise RuntimeError("Prediction file contains duplicate sample_id values")
    expected_ids = set(map(str, cache.data["sample_ids"]))
    actual_ids = set(prediction_ids)
    if actual_ids != expected_ids:
        raise RuntimeError(
            f"Prediction/cache sample_id mismatch: missing={len(expected_ids - actual_ids)}, "
            f"unexpected={len(actual_ids - expected_ids)}"
        )
    by_sample_id = {str(p.get("sample_id", "")): p for p in preds if p.get("sample_id")}
    rerank_samples, pred_idx, gt_idx, parsed_responses, selected_scores, ordered_ids = [], [], [], [], [], []
    probabilities = torch.softmax(fused_logits, dim=-1)
    for i in range(len(cache)):
        sample_id = str(cache.data["sample_ids"][i])
        parsed = by_sample_id[sample_id].get("parsed", {})
        try:
            choice_rank = int(str(parsed.get("Choice", "")).strip())
        except ValueError:
            choice_rank = -1
        choice = topk_idx[i][choice_rank - 1] if 1 <= choice_rank <= len(topk_idx[i]) else -1
        rerank_samples.append(RerankSample(gt=labels[i], frontend_topk=topk_idx[i], llm_choice=choice))
        pred_idx.append(choice)
        gt_idx.append(labels[i])
        parsed_responses.append(parsed)
        selected_scores.append(float(probabilities[i, choice]) if choice >= 0 else 0.0)
        ordered_ids.append(sample_id)

    profiles = {}
    if args.species_profile_audit:
        profiles = json.loads(Path(args.species_profile_audit).read_text(encoding="utf-8"))
    species_names = [name for name, _ in sorted(species_index.items(), key=lambda item: item[1])]
    scene_references = {}
    if args.queries:
        query_records = [
            json.loads(line) for line in Path(args.queries).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        scene_references = {
            str(record["sample_id"]): str(record.get("evaluation_image_description", "")).strip()
            for record in query_records
        }
        if set(scene_references) != expected_ids or any(not value for value in scene_references.values()):
            raise RuntimeError("Evaluation queries must provide one non-empty scene reference per Test sample")

    metrics = {
        "metadata": metadata,
        "reranking": compute_reranking_metrics(rerank_samples, args.top_k),
        "hierarchy": compute_hierarchy_metrics(pred_idx, gt_idx, cache.hierarchy_maps),
        "response_quality": compute_response_quality(
            parsed_responses, pred_idx, topk_idx, species_names, profiles,
            sample_ids=ordered_ids, scene_references=scene_references,
            selected_frontend_scores=selected_scores,
        ),
    }
    generation_rows = [p.get("_generation", {}) or {} for p in preds]
    metrics["generation_completion"] = {
        "eos_completion_rate": 100.0 * sum(bool(row.get("eos_reached", False)) for row in generation_rows) / max(len(generation_rows), 1),
        "generation_limit_hit_rate": 100.0 * sum(bool(row.get("hit_max_new_tokens", False)) for row in generation_rows) / max(len(generation_rows), 1),
    }
    text = json.dumps(metrics, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        rerank = metrics["reranking"]
        quality = metrics["response_quality"]
        completion = metrics["generation_completion"]
        summary = [
            "# Forest-LLaVA Test Evaluation", "",
            f"- Samples: {rerank['num_samples']}",
            f"- Frontend Top-1: {rerank['frontend_top1']:.4f}%",
            f"- Frontend Top-{args.top_k} oracle: {rerank['frontend_topk_oracle']:.4f}%",
            f"- LLM reranked Top-1: {rerank['llm_reranked_top1']:.4f}%",
            f"- Recognition preservation: {'PASS' if rerank['llm_reranked_top1'] >= rerank['frontend_top1'] else 'FAIL'}",
            f"- Net gain: {rerank['net_gain']:.4f}pp",
            f"- Damage rate: {rerank['damage_rate']:.4f}%",
            f"- Candidate-constraint violation rate: {quality['candidate_constraint_violation_rate']:.4f}%",
            f"- Complete response format: {quality['format_complete_rate']:.4f}%",
            f"- Image-description present: {quality['image_description_present_rate']:.4f}%",
            f"- Species-knowledge present: {quality['species_knowledge_present_rate']:.4f}%",
            f"- Image-description reference token F1: {quality['image_description_reference_token_f1']:.4f}%",
            f"- Species-knowledge reference token F1: {quality['species_knowledge_reference_token_f1']:.4f}%",
            f"- EOS generation completion: {completion['eos_completion_rate']:.4f}%",
            f"- Generation-limit hit rate: {completion['generation_limit_hit_rate']:.4f}%",
            "- Test was evaluated once after checkpoint selection on Validation.",
        ]
        (output.parent / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
