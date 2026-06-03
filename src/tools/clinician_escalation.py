from __future__ import annotations

from src.models.schemas import ReviewFlag, ToolResult


def escalate_to_clinician(
    category: str,
    message: str,
    severity: str = "medium",
    source: list[str] | None = None,
) -> ToolResult:
    flag = ReviewFlag(
        category=category,
        message=message,
        severity=severity,
        source=source or [],
    )
    return ToolResult(
        tool_name="escalate_to_clinician",
        success=True,
        payload={"review_flag": flag.model_dump()},
    )
