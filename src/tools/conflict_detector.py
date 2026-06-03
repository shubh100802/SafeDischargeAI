from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.models.schemas import ConflictItem, ToolResult
from src.tools.gemini_client import GeminiClient
from src.tools.prompts import build_conflict_detection_prompt


CONFLICT_FIELDS = {
    "patient_name": {"labels": {"patient_name"}, "category": "demographics"},
    "admission_date": {"labels": {"admission_date"}, "category": "date"},
    "discharge_date": {"labels": {"discharge_date"}, "category": "date"},
    "diagnosis": {"labels": {"diagnosis", "principal_diagnosis"}, "category": "diagnosis"},
    "allergies": {"labels": {"allergies"}, "category": "allergy"},
}


def detect_conflicts(facts: list[dict[str, Any]], gemini_client: GeminiClient) -> ToolResult:
    grouped: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    for fact in facts:
        category = fact.get("category")
        label = fact.get("label")
        value = str(fact.get("value", "")).strip()
        source = fact.get("source", "unknown_source")
        if not value:
            continue
        for field_name, rules in CONFLICT_FIELDS.items():
            if category == rules["category"] and label in rules["labels"]:
                grouped[field_name][value].append(source)

    conflicts: list[ConflictItem] = []
    for field_name, value_map in grouped.items():
        if len(value_map) > 1:
            conflicts.append(
                ConflictItem(
                    field_name=field_name,
                    values=list(value_map.keys()),
                    sources=[src for sources in value_map.values() for src in sources],
                    description=f"Multiple conflicting values found for {field_name}.",
                )
            )

    if not conflicts and gemini_client.enabled:
        # Secondary Gemini pass for narrative conflicts that rules may miss.
        narrative_prompt = build_conflict_detection_prompt(facts)
        response = gemini_client.generate_json(narrative_prompt, fallback={"conflicts": []})
        for item in response.get("conflicts", []):
            try:
                conflicts.append(ConflictItem(**item))
            except Exception:
                continue

    return ToolResult(
        tool_name="detect_conflicts",
        success=True,
        payload={"conflicts": [conflict.model_dump() for conflict in conflicts]},
    )
