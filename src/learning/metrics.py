from __future__ import annotations

from dataclasses import dataclass
from typing import Any


FIELD_PATHS = [
    "patient_demographics.patient_name",
    "patient_demographics.age",
    "patient_demographics.sex",
    "patient_demographics.patient_identifier",
    "admission_date",
    "discharge_date",
    "principal_diagnosis",
    "secondary_diagnoses",
    "hospital_course",
    "procedures",
    "discharge_medications",
    "medication_changes",
    "allergies",
    "follow_up_instructions",
    "pending_results",
    "discharge_condition",
]


def _get_field(summary: dict[str, Any], path: str) -> Any:
    current: Any = summary
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _canonical_value(node: Any) -> Any:
    if isinstance(node, dict) and "value" in node:
        return node.get("value")
    return node


def _normalize_text(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ",".join(_normalize_text(item) for item in value) + "]"
    if isinstance(value, dict):
        items = []
        for key in sorted(value.keys()):
            if key in {"source", "rationale"}:
                continue
            items.append(f"{key}:{_normalize_text(value[key])}")
        return "{" + ",".join(items) + "}"
    return " ".join(str(value).split()).strip().lower()


def _summary_to_canonical_text(summary: dict[str, Any]) -> str:
    lines = []
    for path in FIELD_PATHS:
        node = _get_field(summary, path)
        lines.append(f"{path}={_normalize_text(_canonical_value(node))}")
    return "\n".join(lines)


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            substitute_cost = previous[j - 1] + (char_a != char_b)
            current.append(min(insert_cost, delete_cost, substitute_cost))
        previous = current
    return previous[-1]


@dataclass
class LearningMetrics:
    baseline_text: str
    edited_text: str
    normalized_edit_distance: float
    reward: float
    section_level_accuracy: float
    edit_count: int

    @classmethod
    def from_summaries(cls, baseline_summary: dict[str, Any], edited_summary: dict[str, Any]) -> "LearningMetrics":
        baseline_text = _summary_to_canonical_text(baseline_summary)
        edited_text = _summary_to_canonical_text(edited_summary)
        distance = _levenshtein_distance(baseline_text, edited_text)
        normalized = distance / max(len(baseline_text), len(edited_text), 1)
        reward = max(0.0, 1.0 - normalized)

        matches = 0
        total = 0
        for path in FIELD_PATHS:
            total += 1
            if _normalize_text(_canonical_value(_get_field(baseline_summary, path))) == _normalize_text(
                _canonical_value(_get_field(edited_summary, path))
            ):
                matches += 1
        accuracy = matches / total if total else 0.0
        edit_count = sum(
            1
            for path in FIELD_PATHS
            if _normalize_text(_canonical_value(_get_field(baseline_summary, path)))
            != _normalize_text(_canonical_value(_get_field(edited_summary, path)))
        )

        return cls(
            baseline_text=baseline_text,
            edited_text=edited_text,
            normalized_edit_distance=normalized,
            reward=reward,
            section_level_accuracy=accuracy,
            edit_count=edit_count,
        )

