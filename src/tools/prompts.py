from __future__ import annotations

import json
from typing import Any


def _safety_prefix() -> str:
    return (
        "You are assisting with a clinician-review discharge summary workflow.\n"
        "Only use facts present in supplied documents.\n"
        "Never infer, guess, merge, or fabricate clinical facts.\n"
        "If evidence is incomplete, omit the fact rather than inventing it.\n"
        "Preserve source identifiers exactly.\n"
    )


def build_information_extraction_prompt(documents: list[dict[str, Any]], schema_hint: dict[str, Any]) -> str:
    snippets: list[str] = []
    for document in documents:
        for page in document.get("pages", []):
            text = (page.get("text") or "").strip()
            if text:
                snippets.append(f"[SOURCE: {page['source']}]\n{text[:4000]}")
    joined_text = "\n\n".join(snippets[:30])
    return (
        f"{_safety_prefix()}\n"
        "Extract structured facts relevant to discharge summary drafting.\n"
        "Capture demographics, dates, diagnoses, medications, procedures, allergies, follow-up, pending results, "
        "hospital course, and discharge condition.\n"
        f"Return JSON exactly matching:\n{json.dumps(schema_hint)}\n\n"
        f"Document text:\n{joined_text}"
    )


def build_diagnosis_extraction_prompt(document_text: str) -> str:
    return (
        f"{_safety_prefix()}\n"
        "Extract only explicit diagnoses from the text below.\n"
        "Separate principal diagnosis from secondary diagnoses only when the text clearly distinguishes them.\n"
        "Return concise JSON with values and source labels.\n\n"
        f"Text:\n{document_text}"
    )


def build_medication_extraction_prompt(document_text: str) -> str:
    return (
        f"{_safety_prefix()}\n"
        "Extract only explicit medication orders or medication list items.\n"
        "Include dose, route, frequency, duration, phase if stated, and source.\n"
        "Do not infer missing reasons or normalize names beyond the visible text.\n\n"
        f"Text:\n{document_text}"
    )


def build_conflict_detection_prompt(facts: list[dict[str, Any]]) -> str:
    return (
        f"{_safety_prefix()}\n"
        "Review the extracted facts and report only direct contradictions.\n"
        "Examples: different patient name, different diagnosis, different discharge date, conflicting allergy, "
        "conflicting medication instruction.\n"
        "Return JSON with field_name, values, sources, and description.\n\n"
        f"Facts:\n{json.dumps(facts[:100], ensure_ascii=False)}"
    )


def build_discharge_summary_generation_prompt(facts: list[dict[str, Any]]) -> str:
    return (
        f"{_safety_prefix()}\n"
        "Draft a structured discharge summary using only the explicit facts below.\n"
        "Any unsupported field must be marked MISSING, PENDING, or CONFLICT DETECTED.\n"
        "Every field must retain its evidence source.\n\n"
        f"Facts:\n{json.dumps(facts[:150], ensure_ascii=False)}"
    )
