"""Species profile helpers for ForestCLIP semantic alignment.

The training labels only contain a four-level taxonomy.  For CLIP-style
alignment this is a weak text signal, so the helpers below optionally attach a
separate species description/profile while keeping taxonomy text and geo aux as
independent semantic anchors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping


CSV_LEVELS = ["level0", "level1_family", "level2_genus", "level3_species"]


def normalize_species_name(name: object) -> str:
    return str(name or "").strip().replace("_", " ")


def load_species_profiles(path: str | None) -> Dict[str, Any]:
    """Load optional species profiles.

    Accepted JSON formats:
      - {"Quercus alba": "description text"}
      - {"Quercus alba": {"description": "...", "habitat": "..."}}
      - [{"species": "Quercus alba", "description": "..."}]
    Missing files intentionally return an empty dict so smoke/formal scripts can
    run before the curated profile asset is ready.
    """
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        out: Dict[str, Any] = {}
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            species = (
                item.get("species")
                or item.get("level3_species")
                or item.get("scientific_name")
                or item.get("latin_name")
            )
            key = normalize_species_name(species)
            if key:
                out[key] = dict(item)
        return out
    if isinstance(raw, Mapping):
        return {
            normalize_species_name(k): v
            for k, v in raw.items()
            if not str(k).startswith("_")
        }
    return {}


def _compact_join(parts: Iterable[object], sep: str = " ") -> str:
    values = [str(x).strip() for x in parts if str(x or "").strip()]
    return sep.join(values)


def _profile_text(profile: Any) -> str:
    if isinstance(profile, str):
        return profile.strip()
    if not isinstance(profile, Mapping):
        return ""
    priority_keys = [
        "description",
        "profile",
        "summary",
        "morphology",
        "leaves",
        "bark",
        "habitat",
        "ecology",
        "soil",
        "growth",
        "carbon",
        "wood",
        "uses",
    ]
    parts = []
    for key in priority_keys:
        value = profile.get(key)
        if isinstance(value, list):
            value = "; ".join(str(x).strip() for x in value if str(x or "").strip())
        if str(value or "").strip():
            parts.append(str(value).strip())
    return _compact_join(parts)


def taxonomy_prompt(item: Mapping[str, object], prompt_style: str = "sentence") -> str:
    level0 = str(item.get("level0", "")).strip()
    family = str(item.get("level1_family", "")).strip()
    genus = str(item.get("level2_genus", "")).strip()
    species = normalize_species_name(item.get("level3_species", ""))
    if prompt_style == "ggt":
        return "[SEP]".join([level0, family, genus, species])
    if species:
        return f"A tree species of {species}, genus {genus}, family {family}, belonging to {level0}."
    if genus:
        return f"A tree genus of {genus}, family {family}, belonging to {level0}."
    if family:
        return f"A tree family of {family}, belonging to {level0}."
    return f"A tree type belonging to {level0}."


def fallback_profile_prompt(item: Mapping[str, object]) -> str:
    """Structured fallback used when curated descriptions are unavailable."""
    level0 = str(item.get("level0", "")).strip()
    family = str(item.get("level1_family", "")).strip()
    genus = str(item.get("level2_genus", "")).strip()
    species = normalize_species_name(item.get("level3_species", ""))
    location = str(item.get("location", "")).strip()
    growth_form = str(item.get("growth_form", "")).strip()
    parts = [
        f"{species} is a forest tree species" if species else "This is a forest tree taxon",
        f"in genus {genus}" if genus else "",
        f"and family {family}" if family else "",
        f"classified as {level0}" if level0 else "",
    ]
    text = _compact_join(parts)
    extras = []
    if location:
        extras.append(f"It is observed in {location}.")
    if growth_form:
        extras.append(f"Growth form: {growth_form}.")
    return _compact_join([text + ".", *extras])


def description_prompt(item: Mapping[str, object]) -> str:
    species = normalize_species_name(item.get("level3_species", ""))
    common = item.get("common_name") or item.get("common_names")
    if isinstance(common, list):
        common_text = ", ".join(str(x).strip() for x in common if str(x or "").strip())
    else:
        common_text = str(common or "").strip()
    profile = _profile_text(item.get("species_profile") or item.get("profile") or item.get("description"))
    if profile:
        prefix = species
        if common_text:
            prefix = f"{species} ({common_text})"
        return _compact_join([prefix, profile], sep=". ")
    return fallback_profile_prompt(item)


def _trim_dangling_words(text: str) -> str:
    words = text.strip().rstrip(" ,;:.").split()
    dangling = {
        "and",
        "or",
        "with",
        "for",
        "of",
        "in",
        "to",
        "from",
        "by",
        "has",
        "have",
        "make",
        "makes",
        "including",
    }
    while words and words[-1].lower() in dangling:
        words.pop()
    return " ".join(words).strip()


def _ascii_text(value: object) -> str:
    text = str(value or "").strip()
    return " ".join(text.split()) if text.isascii() else ""


def _first_sentence(value: object) -> str:
    text = str(value or "").strip().replace("\n", " ")
    text = " ".join(text.split())
    if not text:
        return ""
    for marker in (". ",):
        idx = text.find(marker)
        if idx >= 0:
            return text[: idx + 1].strip()
    return text.strip()


def _short_text(value: object, max_words: int = 24, require_complete: bool = False) -> str:
    text = _first_sentence(value)
    if not text:
        return ""
    words = text.split()
    if not words:
        return ""
    if len(words) <= max_words:
        trimmed = _trim_dangling_words(" ".join(words)).rstrip(" ,;:.")
        return f"{trimmed}." if trimmed else ""
    if require_complete:
        return ""
    return _trim_dangling_words(" ".join(words[:max_words])).rstrip(" ,;:.") + "."


def _safe_profile_sentence(value: object, max_words: int = 18) -> str:
    """Pick a short ecological sentence while dropping geographic leakage."""
    text = " ".join(str(value or "").replace("\n", " ").split())
    if not text:
        return ""
    chunks = []
    for part in text.replace("; ", ". ").split(". "):
        part = part.strip(" .;")
        if part:
            chunks.append(part)
    for chunk in chunks:
        lowered = f" {chunk.lower()} "
        if _contains_geo_leakage(lowered) or _looks_like_non_ecology(lowered):
            continue
        sentence = _short_text(chunk, max_words=max_words, require_complete=False)
        if sentence:
            return sentence
    return ""


_GEO_LEAKAGE_MARKERS = (
    " distribution",
    " distributed",
    " native to",
    " range",
    " region",
    " regions",
    " north america",
    " american",
    " united states",
    " canada",
    " mexico",
    " eastern ",
    " western ",
    " central ",
    " southern ",
    " northern ",
    " mountain",
    " mountains",
    " latitude",
    " longitude",
    " elevation",
    " altitude",
)


_NON_ECOLOGY_MARKERS = (
    " timber",
    " pulpwood",
    " furniture",
    " flooring",
    " cooperage",
    " ornamental",
    " fruit",
    " forestry",
    " management",
    " economic",
    " valuable",
    " wood ",
    " hardwood",
    " softwood",
    " restoration",
    " carbon",
    " biomass",
)


def _contains_geo_leakage(text: object) -> bool:
    lowered = f" {str(text or '').lower()} "
    return any(marker in lowered for marker in _GEO_LEAKAGE_MARKERS)


def _looks_like_non_ecology(text: object) -> bool:
    lowered = f" {str(text or '').lower()} "
    return any(marker in lowered for marker in _NON_ECOLOGY_MARKERS)


def _safe_common_name(value: object) -> str:
    if isinstance(value, list):
        value = next((str(x).strip() for x in value if str(x or "").strip()), "")
    text = _ascii_text(value)
    lowered = text.lower()
    noisy_markers = (" ser. ", "complex", "group", "subg.", "sect.")
    if any(marker in f" {lowered} " for marker in noisy_markers):
        return ""
    if text.endswith("s") and " " in text:
        return ""
    return text


def _functional_carbon_cue(level0: str) -> str:
    lowered = level0.lower()
    if "evergreen" in lowered and "needle" in lowered:
        return "canopy persistence, woody biomass, stand longevity, and forestry use"
    if "evergreen" in lowered and "broad" in lowered:
        return "persistent broadleaf canopy, woody biomass, and restoration value"
    if "deciduous" in lowered and "needle" in lowered:
        return "seasonal needleleaf phenology, woody biomass, and stand productivity"
    if "deciduous" in lowered and "broad" in lowered:
        return "seasonal broadleaf productivity, woody biomass, and forestry use"
    return "tree functional type, canopy structure, woody biomass, and forestry use"


def _functional_ecology_cue(level0: str) -> str:
    lowered = level0.lower()
    if "evergreen" in lowered and "needle" in lowered:
        return "evergreen needleleaf stands usually keep persistent canopy cover and stable seasonal greenness."
    if "evergreen" in lowered and "broad" in lowered:
        return "evergreen broadleaf stands usually keep dense canopy cover and stable seasonal foliage."
    if "deciduous" in lowered and "needle" in lowered:
        return "deciduous needleleaf stands show seasonal canopy change while retaining conifer-like crown structure."
    if "deciduous" in lowered and "broad" in lowered:
        return "deciduous broadleaf stands show strong seasonal leaf-on and leaf-off canopy change."
    return "forest functional type, canopy form, and seasonal phenology provide ecological context."


def _remote_sensing_cue(level0: str) -> str:
    lowered = level0.lower()
    if "evergreen" in lowered and "needle" in lowered:
        return "persistent green needle canopy, conifer-like crown texture, and relatively stable seasonal reflectance"
    if "evergreen" in lowered and "broad" in lowered:
        return "persistent broadleaf canopy, stable greenness, and dense crown cover"
    if "deciduous" in lowered and "needle" in lowered:
        return "needleleaf crown structure with seasonal leaf-off or color-change phenology"
    if "deciduous" in lowered and "broad" in lowered:
        return "broadleaf canopy texture, strong seasonal greenness, and visible leaf-on or leaf-off phenology"
    return "canopy texture, seasonal spectral response, and forest functional type"


def _forest_type_phrase(level0: str) -> str:
    lowered = level0.lower()
    if "evergreen" in lowered and "needle" in lowered:
        return "evergreen needleleaf forest"
    if "evergreen" in lowered and "broad" in lowered:
        return "evergreen broadleaf forest"
    if "deciduous" in lowered and "needle" in lowered:
        return "deciduous needleleaf forest"
    if "deciduous" in lowered and "broad" in lowered:
        return "deciduous broadleaf forest"
    return f"{level0} forest functional type" if level0 else "forest functional type"


def _phenology_cue(level0: str) -> str:
    lowered = level0.lower()
    if "evergreen" in lowered and "needle" in lowered:
        return "persistent needle foliage with stable canopy greenness"
    if "evergreen" in lowered and "broad" in lowered:
        return "persistent broadleaf foliage with stable canopy cover"
    if "deciduous" in lowered and "needle" in lowered:
        return "seasonal canopy change with conifer-like crown structure"
    if "deciduous" in lowered and "broad" in lowered:
        return "leaf-on and leaf-off change with strong greenness variation"
    return "seasonal canopy state and forest phenology"


def _modality_remote_sensing_cue(level0: str, modality: str = "fusion") -> str:
    """Return conservative image-side context without sensor physics claims."""
    modality = str(modality or "fusion").lower()
    if modality in {"geo", "geoclip", "geo_text"}:
        return ""
    return "remote-sensing imagery observes forest canopy form, texture, and seasonal condition"


def _species_ecology_cue(item: Mapping[str, object], level0: str) -> str:
    candidates = [
        item.get("ecology"),
        item.get("habitat"),
        item.get("morphology"),
    ]
    raw = ""
    for candidate in candidates:
        text = _safe_profile_sentence(candidate, max_words=18)
        if text:
            raw = text
            break
    lowered = raw.lower()
    generic_prefixes = (
        "it is treated as",
        "tree functional type",
        "this field is",
    )
    if not raw or lowered.startswith(generic_prefixes):
        return _functional_ecology_cue(level0)
    return raw or _functional_ecology_cue(level0)


def forest_rich_prompt(item: Mapping[str, object], modality: str = "fusion") -> str:
    """Compact forest-species prompt without geographic distribution fields.

    The prompt contains common name, ecological context, forest type, generic
    image context, and phenology.  Modality="geo" omits visual context so
    Geo-only CLIP uses category semantics rather than image-side descriptions.
    """
    level0 = str(item.get("level0", "")).strip()
    family = str(item.get("level1_family", "")).strip()
    genus = str(item.get("level2_genus", "")).strip()
    species = normalize_species_name(item.get("level3_species", ""))
    common_text = _safe_common_name(item.get("common_name") or item.get("common_names"))
    name = species
    if common_text:
        name = f"{species} ({common_text})"
    forest_type = _forest_type_phrase(level0)
    ecology = _species_ecology_cue(item, level0)
    remote = _modality_remote_sensing_cue(level0, modality=modality)
    phenology = _phenology_cue(level0)
    base = f"{name}, genus {genus}, family {family}." if species else "Forest tree taxon."
    parts = [
        base,
        f"Forest type: {forest_type}.",
        f"Ecological niche: {ecology}",
    ]
    if str(modality or "").lower() not in {"geo", "geoclip", "geo_text"}:
        parts.append(f"Image context: {remote}.")
    parts.append(f"Phenology: {phenology}.")
    return _compact_join(parts)


def compact_forest_prompt(item: Mapping[str, object], modality: str = "fusion") -> str:
    """Short frozen-GGT-friendly prompt without geographic leakage.

    This is intentionally much shorter than ``forest_rich_prompt`` because the
    GGT text tower was pretrained with compact taxonomy-like labels.  Modality
    cues are deliberately generic and do not invent species-specific MSI spectra
    or SAR backscatter signatures from the species name.
    """
    level0 = str(item.get("level0", "")).strip()
    family = str(item.get("level1_family", "")).strip()
    genus = str(item.get("level2_genus", "")).strip()
    species = normalize_species_name(item.get("level3_species", ""))
    common_text = _safe_common_name(item.get("common_name") or item.get("common_names"))
    name = species
    if common_text:
        name = f"{species} ({common_text})"
    forest_type = _forest_type_phrase(level0)
    ecology = _species_ecology_cue(item, level0)
    phenology = _phenology_cue(level0)
    modality_key = str(modality or "fusion").lower()
    image_context = "" if modality_key in {"geo", "geoclip", "geo_text"} else (
        "Remote-sensing image context: canopy form, texture, seasonal condition."
    )
    base = f"{name}; genus {genus}; family {family}; {forest_type} tree."
    parts = [
        base,
        f"Ecology: {ecology}",
        f"Phenology: {phenology}.",
        image_context,
    ]
    return _compact_join(parts)


def concise_ecocarbon_prompt(item: Mapping[str, object]) -> str:
    """Short taxonomy-dominant text with ecology/carbon cues, excluding geo.

    Geo/environmental coordinates are represented by the 27-dim auxiliary tower,
    so this prompt intentionally avoids distribution/location/elevation fields.
    """
    level0 = str(item.get("level0", "")).strip()
    family = str(item.get("level1_family", "")).strip()
    genus = str(item.get("level2_genus", "")).strip()
    species = normalize_species_name(item.get("level3_species", ""))
    common_text = _safe_common_name(item.get("common_name") or item.get("common_names"))
    name = species
    if common_text:
        name = f"{species} ({common_text})"

    base = f"{name} is a tree species of the {level0} functional type, genus {genus}, family {family}."
    remote = _remote_sensing_cue(level0)
    ecology = _species_ecology_cue(item, level0)
    forestry = _short_text(_ascii_text(item.get("economic_value") or item.get("wood") or item.get("uses")), max_words=10)
    carbon = _functional_carbon_cue(level0)
    parts = [base]
    parts.append(f"Remote-sensing cue: {remote}.")
    if ecology:
        parts.append(f"Ecology cue: {ecology}")
    carbon_sentence = f"Carbon cue: {carbon} support carbon-sink and forest-management recommendation"
    if forestry:
        carbon_sentence += f"; forestry value includes {forestry.rstrip('.')}"
    parts.append(carbon_sentence.rstrip(" .") + ".")
    return _compact_join(parts)


def enrich_text_item(
    item: Mapping[str, object],
    profiles: Mapping[str, Any] | None = None,
) -> Dict[str, str]:
    """Attach prompt fields while preserving the original taxonomy keys."""
    out: Dict[str, str] = {key: str(item.get(key, "")).strip() for key in CSV_LEVELS}
    for key in ("location", "growth_form", "country_code", "species_key"):
        if str(item.get(key, "")).strip():
            out[key] = str(item.get(key, "")).strip()

    species = normalize_species_name(out.get("level3_species"))
    profile = (profiles or {}).get(species, {})
    if isinstance(profile, Mapping):
        if not out.get("level0") and str(profile.get("level0", "")).strip():
            out["level0"] = str(profile.get("level0", "")).strip()
        if not out.get("level1_family") and str(profile.get("family", "")).strip():
            out["level1_family"] = str(profile.get("family", "")).strip()
        if not out.get("level2_genus") and str(profile.get("genus", "")).strip():
            out["level2_genus"] = str(profile.get("genus", "")).strip()
        for key in ("common_name", "common_names"):
            if key in profile:
                out[key] = profile[key]  # type: ignore[assignment]
        inat = profile.get("inaturalist")
        if not out.get("common_name") and isinstance(inat, Mapping):
            common = str(inat.get("preferred_common_name", "")).strip()
            if common:
                out["common_name"] = common
        for key in (
            "ecology",
            "carbon_relevance",
            "economic_value",
            "wood",
            "uses",
            "habitat",
            "morphology",
        ):
            if str(profile.get(key, "")).strip():
                out[key] = str(profile.get(key, "")).strip()
    out["species_profile"] = _profile_text(profile)
    out["taxonomy_prompt"] = taxonomy_prompt(out)
    out["description_prompt"] = description_prompt(out)
    out["concise_ecocarbon_prompt"] = concise_ecocarbon_prompt(out)
    out["forest_rich_prompt"] = forest_rich_prompt(out, modality="fusion")
    out["forest_rich_optical_prompt"] = forest_rich_prompt(out, modality="optical")
    out["forest_rich_msi_prompt"] = forest_rich_prompt(out, modality="msi")
    out["forest_rich_sar_prompt"] = forest_rich_prompt(out, modality="sar")
    out["forest_rich_geo_prompt"] = forest_rich_prompt(out, modality="geo")
    out["compact_forest_prompt"] = compact_forest_prompt(out, modality="fusion")
    out["compact_forest_optical_prompt"] = compact_forest_prompt(out, modality="optical")
    out["compact_forest_msi_prompt"] = compact_forest_prompt(out, modality="msi")
    out["compact_forest_sar_prompt"] = compact_forest_prompt(out, modality="sar")
    out["compact_forest_geo_prompt"] = compact_forest_prompt(out, modality="geo")
    out["has_species_profile"] = "1" if bool(out["species_profile"]) else "0"
    return out


def enrich_text_items(
    items: Iterable[Mapping[str, object]],
    profiles: Mapping[str, Any] | None = None,
) -> list[Dict[str, str]]:
    return [enrich_text_item(item, profiles) for item in items]
