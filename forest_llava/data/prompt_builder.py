"""Build prompts and structured responses from semantic evidence and model candidates."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

# Placeholders for continuous evidence tokens that are replaced by connector projections.
FUSED_TOKEN = "<fused_semantic>"
GEO_TOKEN = "<geo_semantic>"
SPECIAL_TOKENS: List[str] = [FUSED_TOKEN, GEO_TOKEN]

# Task types.
TASK_CONSTRAINED_RERANK = "constrained_rerank"
TASK_OPEN_IDENTIFICATION = "open_identification"
TASK_TYPES = (TASK_CONSTRAINED_RERANK, TASK_OPEN_IDENTIFICATION)

# System instructions: candidates are evidence, may be reranked, and must not be fabricated.
SYSTEM_PROMPT = (
    "You are a forest remote-sensing assistant specialized in tree-species recognition. "
    "Use the fused visual-semantic evidence as the primary source for identifying and describing "
    "the current remote-sensing patch. Use the independent geographic evidence only as context. "
    "After identifying the species, provide source-verified species knowledge. Internally reassess "
    "the supplied candidate ranking, but treat reranking as secondary to a complete grounded answer. "
    "The first candidate is a prior rather than a confirmed answer. Return a species from "
    "the candidate set when the evidence is sufficient. Report an integer self-assessment from "
    "1/10 to 10/10, separate from the frontend candidate score. Include only scene details and "
    "species attributes supported by the supplied evidence and verified profiles. Silently omit "
    "unsupported details; do not add generic capability disclaimers or resolution-limit statements."
)

CONSTRAINED_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + " For this candidate-constrained task, begin with 'Choice: k', where k is the integer rank "
      "of the selected candidate, followed by Species, Genus, Family, Life form, Frontend score, "
      "Frontend benchmark, Confidence, Image description, and Species knowledge fields. The Species field must match "
      "candidate k exactly. Frontend score is copied from candidate k; Confidence is your integer "
      "1-10 self-assessment. Keep image evidence and general species knowledge clearly separated."
)

OPEN_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + " For this open-answer task, you may select a species outside the supplied candidates only "
      "when the semantic evidence clearly contradicts every candidate."
)

# Natural-language user question templates.
USER_QUESTIONS: List[str] = [
    "What tree species is shown in this remote-sensing image?",
    "What is the most likely tree species in this image? Please give a brief description.",
    "Identify the tree species in this image and briefly describe it.",
]

RESPONSE_FIELDS = (
    "Choice", "Species", "Genus", "Family", "Life form", "Frontend score",
    "Frontend benchmark", "Confidence", "Image description", "Species knowledge",
)


@dataclass
class Candidate:
    """One candidate species with taxonomy fields and a model score."""

    species: str
    score: float
    genus: str
    family: str
    life_form: Optional[str] = None


def format_candidates(candidates: Sequence[Candidate], top_k: int = 10) -> str:
    """Format ordered Top-K candidates as numbered text with three-decimal scores."""
    lines = []
    for index, candidate in enumerate(candidates[:top_k], start=1):
        lines.append(
            f"{index}. {candidate.species} | score={candidate.score:.3f} "
            f"| genus={candidate.genus} | family={candidate.family} "
            f"| life_form={candidate.life_form or 'unknown'}"
        )
    return "\n".join(lines)


def build_internal_evidence(
    available_modalities: str,
    candidates: Sequence[Candidate],
    top_k: int = 10,
    frontend_benchmark_top1: Optional[float] = None,
) -> str:
    """Build internal evidence text from semantic token placeholders, available modalities, and Top-K candidates."""
    header = f"Internal evidence:\n{FUSED_TOKEN} {GEO_TOKEN}"
    modality_line = f"Available visual modalities: {available_modalities}"
    benchmark_line = (
        f"Frozen frontend benchmark Test Top-1: {float(frontend_benchmark_top1):.2f}%"
        if frontend_benchmark_top1 is not None else ""
    )
    candidate_block = f"FusionCLIP+Geo candidates (Top-{top_k}):\n{format_candidates(candidates, top_k)}"
    return "\n".join(part for part in (header, modality_line, benchmark_line, candidate_block) if part)


def choose_user_question(task_type: str, rng=None) -> str:
    """Select a natural-language user question with a reproducible index."""
    if rng is None:
        return USER_QUESTIONS[1]
    return USER_QUESTIONS[int(rng.integers(0, len(USER_QUESTIONS)))]


def system_prompt_for_task(task_type: str) -> str:
    if task_type == TASK_CONSTRAINED_RERANK:
        return CONSTRAINED_SYSTEM_PROMPT
    if task_type == TASK_OPEN_IDENTIFICATION:
        return OPEN_SYSTEM_PROMPT
    raise ValueError(f"Unknown task_type={task_type}")


def build_model_input(
    available_modalities: str,
    candidates: Sequence[Candidate],
    user_question: str,
    top_k: int = 10,
    task_type: str = TASK_CONSTRAINED_RERANK,
    frontend_benchmark_top1: Optional[float] = None,
) -> Dict[str, str]:
    """Build the system, internal-evidence, and user portions of the model input.

This function does not accept ground-truth labels."""
    return {
        "system": system_prompt_for_task(task_type),
        "internal_evidence": build_internal_evidence(
            available_modalities, candidates, top_k, frontend_benchmark_top1
        ),
        "user": user_question,
    }


def build_training_target(
    target_species: str,
    verified_profile: Dict[str, str],
    task_type: str = TASK_CONSTRAINED_RERANK,
    choice_rank: Optional[int] = None,
    confidence_score: Optional[int] = None,
    frontend_score: Optional[float] = None,
    image_description: Optional[str] = None,
    frontend_benchmark_top1: Optional[float] = None,
) -> str:
    """Build the supervised assistant response target for training and validation data."""
    if task_type not in TASK_TYPES:
        raise ValueError(f"Unknown task_type={task_type}")
    genus = verified_profile.get("genus", "")
    family = verified_profile.get("family", "")
    life_form = verified_profile.get("life_form", "")
    if confidence_score is None or not 1 <= int(confidence_score) <= 10:
        raise ValueError("confidence_score must be an integer in [1,10]")
    if frontend_score is None or not 0.0 <= float(frontend_score) <= 1.0:
        raise ValueError("frontend_score must be a probability in [0,1]")
    if not str(image_description or "").strip():
        raise ValueError("sample-specific image_description is required")
    if frontend_benchmark_top1 is None or not 0.0 <= float(frontend_benchmark_top1) <= 100.0:
        raise ValueError("frontend_benchmark_top1 must be a percentage in [0,100]")
    common = verified_profile.get("common_name", "")
    species_knowledge = str(verified_profile.get("species_knowledge", "")).strip()
    if not species_knowledge:
        raise ValueError(f"verified profile for {target_species} lacks species_knowledge")
    if task_type == TASK_CONSTRAINED_RERANK and (
        choice_rank is None or not 1 <= choice_rank <= 10
    ):
        raise ValueError("constrained_rerank target requires choice_rank in [1,10]")
    lines = [
        f"Choice: {choice_rank}" if choice_rank is not None else "Choice: open",
        f"Species: {target_species}",
        f"Genus: {genus}",
        f"Family: {family}",
        f"Life form: {life_form}",
        f"Frontend score: {100.0 * float(frontend_score):.2f}%",
        f"Frontend benchmark: {float(frontend_benchmark_top1):.2f}% Test Top-1",
        f"Confidence: {int(confidence_score)}/10",
        f"Image description: {str(image_description).strip()}",
        f"Species knowledge: {species_knowledge}",
    ]
    if common:
        # A common name may be added as a stable profile field without sample-level information.
        lines[1] = f"Species: {target_species} ({common})"
    return "\n".join(lines)


_FIELD_PATTERN = re.compile(
    r"^(Choice|Species|Genus|Family|Life form|Frontend score|Frontend benchmark|Confidence|Image description|Species knowledge):\s*(.*)$"
)


def parse_response(text: str) -> Dict[str, str]:
    """Parse a structured response into fields for field-level evaluation."""
    fields: Dict[str, str] = {}
    current_key: Optional[str] = None
    for line in text.splitlines():
        match = _FIELD_PATTERN.match(line.strip())
        if match:
            current_key = match.group(1)
            fields[current_key] = match.group(2).strip()
        elif current_key in {"Image description", "Species knowledge"} and line.strip():
            fields[current_key] = (fields.get(current_key, "") + " " + line.strip()).strip()
    # The Species field may include a common name; extract the scientific name.
    if "Species" in fields:
        fields["Species_scientific"] = re.sub(r"\s*\(.*\)\s*$", "", fields["Species"]).strip()
    return fields


def assert_no_ground_truth(payload: Dict[str, object]) -> None:
    """Check that model input fields do not contain ground-truth labels."""
    forbidden = {"ground_truth_species", "species_label", "label", "true_species"}
    leaked = forbidden & set(payload)
    if leaked:
        raise ValueError(f"model input leaked ground-truth fields: {sorted(leaked)}")
