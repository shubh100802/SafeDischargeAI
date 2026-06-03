from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


MISSING_VALUE = "MISSING"
PENDING_VALUE = "PENDING"
CONFLICT_VALUE = "CONFLICT DETECTED"
REVIEW_VALUE = "PENDING CLINICIAN REVIEW"


class EvidenceValue(BaseModel):
    value: Any = Field(default=MISSING_VALUE)
    source: list[str] = Field(default_factory=list)
    status: Literal["ok", "missing", "pending", "conflict", "review"] = "missing"
    rationale: str | None = None


class MedicationItem(BaseModel):
    name: str
    dose: str = MISSING_VALUE
    route: str = MISSING_VALUE
    frequency: str = MISSING_VALUE
    duration: str = MISSING_VALUE
    indication: str = MISSING_VALUE
    source: list[str] = Field(default_factory=list)
    phase: Literal["admission", "inpatient", "discharge", "unknown"] = "unknown"


class MedicationChange(BaseModel):
    medication_name: str
    change_type: Literal["added", "removed", "changed", "unchanged"]
    admission_details: str = MISSING_VALUE
    discharge_details: str = MISSING_VALUE
    documented_reason: str = MISSING_VALUE
    requires_clinician_review: bool = False
    source: list[str] = Field(default_factory=list)


class ConflictItem(BaseModel):
    field_name: str
    values: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    description: str
    requires_clinician_review: bool = True


class ReviewFlag(BaseModel):
    category: str
    message: str
    severity: Literal["low", "medium", "high"] = "medium"
    source: list[str] = Field(default_factory=list)
    resolution_status: Literal["open", "closed"] = "open"


class PatientDemographics(BaseModel):
    patient_name: EvidenceValue = Field(default_factory=EvidenceValue)
    age: EvidenceValue = Field(default_factory=EvidenceValue)
    sex: EvidenceValue = Field(default_factory=EvidenceValue)
    patient_identifier: EvidenceValue = Field(default_factory=EvidenceValue)


class DischargeSummary(BaseModel):
    patient_demographics: PatientDemographics = Field(default_factory=PatientDemographics)
    admission_date: EvidenceValue = Field(default_factory=EvidenceValue)
    discharge_date: EvidenceValue = Field(default_factory=EvidenceValue)
    principal_diagnosis: EvidenceValue = Field(default_factory=EvidenceValue)
    secondary_diagnoses: EvidenceValue = Field(
        default_factory=lambda: EvidenceValue(value=[], status="missing")
    )
    hospital_course: EvidenceValue = Field(default_factory=EvidenceValue)
    procedures: EvidenceValue = Field(default_factory=lambda: EvidenceValue(value=[], status="missing"))
    discharge_medications: EvidenceValue = Field(
        default_factory=lambda: EvidenceValue(value=[], status="missing")
    )
    medication_changes: EvidenceValue = Field(
        default_factory=lambda: EvidenceValue(value=[], status="missing")
    )
    allergies: EvidenceValue = Field(default_factory=EvidenceValue)
    follow_up_instructions: EvidenceValue = Field(default_factory=EvidenceValue)
    pending_results: EvidenceValue = Field(default_factory=lambda: EvidenceValue(value=[], status="missing"))
    discharge_condition: EvidenceValue = Field(default_factory=EvidenceValue)
    clinician_review_flags: list[ReviewFlag] = Field(default_factory=list)


class TraceEntry(BaseModel):
    step: int
    reasoning: str
    selected_tool: str
    input: dict[str, Any]
    result: dict[str, Any]
    next_action: str


class ExtractedFact(BaseModel):
    category: str
    label: str
    value: str
    source: str
    confidence: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    tool_name: str
    success: bool
    payload: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
