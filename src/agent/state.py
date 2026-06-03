from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from src.models.schemas import DischargeSummary, ExtractedFact, TraceEntry


class DocumentRecord(BaseModel):
    file_name: str
    file_path: str
    pages: list[dict] = Field(default_factory=list)
    extraction_method: str = "unknown"
    read_errors: list[str] = Field(default_factory=list)


class AgentState(BaseModel):
    patient_folder: str
    use_cache: bool = False
    refresh_cache: bool = False
    debug: bool = False
    iteration: int = 0
    max_iterations: int = 10
    documents: list[DocumentRecord] = Field(default_factory=list)
    facts: list[ExtractedFact] = Field(default_factory=list)
    medication_changes: list[dict] = Field(default_factory=list)
    summary: DischargeSummary = Field(default_factory=DischargeSummary)
    conflicts: list[dict] = Field(default_factory=list)
    trace: list[TraceEntry] = Field(default_factory=list)
    open_flags: list[dict] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    completed_tools: list[str] = Field(default_factory=list)
    stats: dict = Field(default_factory=dict)
    validation_report: list[dict] = Field(default_factory=list)
    confidence_report: dict = Field(default_factory=dict)

    def patient_path(self) -> Path:
        return Path(self.patient_folder)

    def add_error(self, message: str) -> None:
        if message not in self.errors:
            self.errors.append(message)

    def mark_tool_complete(self, tool_name: str) -> None:
        if tool_name not in self.completed_tools:
            self.completed_tools.append(tool_name)
