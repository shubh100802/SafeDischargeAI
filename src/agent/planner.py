from __future__ import annotations

from src.agent.state import AgentState


class Planner:
    ordered_tools = [
        "read_patient_documents",
        "extract_structured_information",
        "detect_conflicts",
        "medication_reconciliation",
        "compose_summary",
        "safety_validator",
    ]

    def choose_next_action(self, state: AgentState) -> tuple[str, str]:
        if "read_patient_documents" not in state.completed_tools:
            return "read_patient_documents", "No documents have been ingested yet."
        if "extract_structured_information" not in state.completed_tools:
            return "extract_structured_information", "Facts must be extracted before summarization."
        if "detect_conflicts" not in state.completed_tools:
            return "detect_conflicts", "Conflicts must be surfaced before finalizing the draft."
        if "medication_reconciliation" not in state.completed_tools:
            return "medication_reconciliation", "Medication changes are still missing."
        if "compose_summary" not in state.completed_tools:
            return "compose_summary", "A structured summary draft has not been built yet."
        if "safety_validator" not in state.completed_tools:
            return "safety_validator", "The draft needs a final safety pass."
        return "stop", "All required stages completed or no further safe action is available."
