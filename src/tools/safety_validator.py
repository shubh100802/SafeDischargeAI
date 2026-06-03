from __future__ import annotations

from typing import Any

from src.models.schemas import CONFLICT_VALUE, MISSING_VALUE, PENDING_VALUE, ToolResult


def _validate_evidence_field(
    field_name: str,
    field_value: dict[str, Any],
    issues: list[str],
    missing_fields: list[str],
) -> None:
    value = field_value.get("value")
    sources = field_value.get("source", [])
    status = field_value.get("status")
    if value in (MISSING_VALUE, None, [], "") or status == "missing":
        missing_fields.append(field_name)
        issues.append(f"{field_name} is missing and requires clinician review.")
    if value == CONFLICT_VALUE or status == "conflict":
        issues.append(f"{field_name} contains conflicting information.")
    if value == PENDING_VALUE or status == "pending":
        issues.append(f"{field_name} remains pending.")
    if value not in (MISSING_VALUE, CONFLICT_VALUE, PENDING_VALUE, None, [], "") and not sources:
        issues.append(f"{field_name} has no evidence source.")


def safety_validator(summary: dict[str, Any]) -> ToolResult:
    issues: list[str] = []
    missing_fields: list[str] = []

    for field_name, field_value in summary.items():
        if field_name == "clinician_review_flags":
            continue
        if isinstance(field_value, dict) and {"value", "source", "status"}.issubset(field_value.keys()):
            _validate_evidence_field(field_name, field_value, issues, missing_fields)
        elif field_name == "patient_demographics" and isinstance(field_value, dict):
            for demo_field_name, demo_field_value in field_value.items():
                if isinstance(demo_field_value, dict) and {"value", "source", "status"}.issubset(
                    demo_field_value.keys()
                ):
                    _validate_evidence_field(
                        f"patient_demographics.{demo_field_name}",
                        demo_field_value,
                        issues,
                        missing_fields,
                    )

    success = not any("no evidence source" in issue.lower() for issue in issues)
    return ToolResult(
        tool_name="safety_validator",
        success=success,
        payload={"issues": issues, "missing_fields": missing_fields},
        warnings=issues,
    )
