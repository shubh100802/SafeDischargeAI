from __future__ import annotations

from typing import Any

from src.models.schemas import MedicationChange, ToolResult


def _normalize_name(name: str) -> str:
    cleaned = " ".join(name.lower().split())
    cleaned = cleaned.replace("tab.", "").replace("tab ", "")
    cleaned = cleaned.replace("tablet ", "")
    cleaned = cleaned.replace("inj.", "").replace("inj ", "")
    cleaned = cleaned.replace("cap.", "").replace("cap ", "")
    return " ".join(cleaned.split())


def medication_reconciliation(facts: list[dict[str, Any]]) -> ToolResult:
    admission: dict[str, dict[str, Any]] = {}
    discharge: dict[str, dict[str, Any]] = {}

    for fact in facts:
        if fact.get("category") != "medication":
            continue
        value = fact.get("value", "").strip()
        if not value:
            continue
        phase = fact.get("metadata", {}).get("phase", "unknown")
        key = _normalize_name(value)
        if phase == "admission":
            existing = admission.get(key)
            if not existing or len(value) > len(str(existing.get("value", ""))):
                admission[key] = fact
        elif phase == "discharge":
            existing = discharge.get(key)
            if not existing or len(value) > len(str(existing.get("value", ""))):
                discharge[key] = fact

    changes: list[MedicationChange] = []
    all_keys = sorted(set(admission) | set(discharge))
    for key in all_keys:
        in_admission = key in admission
        in_discharge = key in discharge
        admission_fact = admission.get(key)
        discharge_fact = discharge.get(key)

        if in_admission and not in_discharge:
            changes.append(
                MedicationChange(
                    medication_name=admission_fact["value"],
                    change_type="removed",
                    admission_details=admission_fact["value"],
                    source=[admission_fact["source"]],
                    requires_clinician_review=True,
                )
            )
        elif in_discharge and not in_admission:
            changes.append(
                MedicationChange(
                    medication_name=discharge_fact["value"],
                    change_type="added",
                    discharge_details=discharge_fact["value"],
                    source=[discharge_fact["source"]],
                    requires_clinician_review=True,
                )
            )
        elif in_admission and in_discharge:
            admission_details = admission_fact["value"]
            discharge_details = discharge_fact["value"]
            change_type = "unchanged" if admission_details == discharge_details else "changed"
            changes.append(
                MedicationChange(
                    medication_name=discharge_fact["value"],
                    change_type=change_type,
                    admission_details=admission_details,
                    discharge_details=discharge_details,
                    documented_reason=discharge_fact.get("metadata", {}).get("reason", "MISSING"),
                    requires_clinician_review=change_type != "unchanged"
                    and discharge_fact.get("metadata", {}).get("reason") in (None, "", "MISSING"),
                    source=[admission_fact["source"], discharge_fact["source"]],
                )
            )

    deduped_changes: list[MedicationChange] = []
    seen_changes: set[tuple[str, str, str, str, str]] = set()
    for change in changes:
        key = (
            _normalize_name(change.medication_name),
            change.change_type,
            _normalize_name(change.admission_details),
            _normalize_name(change.discharge_details),
            _normalize_name(change.documented_reason),
        )
        if key in seen_changes:
            continue
        seen_changes.add(key)
        deduped_changes.append(change)

    return ToolResult(
        tool_name="medication_reconciliation",
        success=True,
        payload={"medication_changes": [change.model_dump() for change in deduped_changes]},
    )
