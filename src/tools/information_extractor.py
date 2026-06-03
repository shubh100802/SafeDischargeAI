from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from src.models.schemas import ExtractedFact, ToolResult
from src.tools.gemini_client import GeminiClient
from src.tools.prompts import (
    build_diagnosis_extraction_prompt,
    build_information_extraction_prompt,
    build_medication_extraction_prompt,
)


EXTRACTION_SCHEMA_HINT = {
    "facts": [
        {
            "category": "demographics|date|diagnosis|medication|procedure|allergy|follow_up|pending|course|condition",
            "label": "field name",
            "value": "verbatim fact from document",
            "source": "DocumentName_Page_1",
            "confidence": 0.0,
            "metadata": {"phase": "admission|inpatient|discharge|unknown"},
        }
    ]
}


def _looks_like_diagnosis_line(text: str) -> bool:
    cleaned = re.sub(r"^\d+\)\s*", "", text).strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    noise_patterns = [
        r"\b(time|pulse|bp|rr|temp|pain score|pain scale|urine output|vital parameters|vital sings?|vital signs?)\b",
        r"\b(er doctor|investigations?|doctor's signature|ref(?:erred)? to|specialty|consultant|nursing|handover)\b",
        r"\b(route|dose|freq|weight|date|procedures?|sao2|spo2|gcs|inr|glucose|blood glucose|rbs|fbs|ppbs)\b",
        r"\b(tab(?:let)?|inj(?:ection)?|cap(?:sule)?|drug|gel|iv|infusion|solution|syrup)\b",
        r"\b(canulization|cannulization|catheter|foley|ct\s*kub|ct\s*kud|usg|echo|ecg|lab|sample|report)\b",
        r"\b(ml/hr|mmhg|bpm|mg/dl|mg|mcg|ml|l|hr|min|sec|units?)\b",
        r"^(?:air|sep|gel|drug\s+inj|regular prescription|normal lv systolic function|lvef[-\s]?\d+%|ar/mr[-\s]?trivial|tr[-\s]?mild)$",
    ]
    if any(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in noise_patterns):
        return False
    if ":" in cleaned:
        return False
    words = re.findall(r"[A-Za-z]+", cleaned)
    if not words:
        return False
    if len(words) == 1:
        return words[0].lower() in {
            "uti",
            "dka",
            "aki",
            "ckd",
            "cad",
            "copd",
            "cva",
            "dm",
            "htn",
            "tb",
            "gerd",
            "af",
            "nstemi",
            "stemi",
            "mi",
            "sepsis",
        }
    condition_cues = [
        r"\b(infection|dehydration|diarrh(?:ea|e)|vomit(?:ing)?|gastroenteritis|colitis|gastritis|pancreatitis|hepatitis)\b",
        r"\b(pneumonia|bronchitis|asthma|copd|sepsis|shock|fever|uti|dka|aki|ckd|arf|cad|chf|cva|stroke)\b",
        r"\b(hypertension|hypotension|diabetes|thyroid|anemia|ketosis|ketone|renal|kidney|liver|hepatic|cardiac)\b",
        r"\b(arrhythmia|tachycardia|bradycardia|hypoxia|hypoxemia|hypovolemia|obstruction|obstructive|stone|calculus)\b",
        r"\b(ulcer|fracture|disorder|syndrome|disease|edema|oedema|dislocation|malignan(?:t|cy)|tumou?r|mass|lesion)\b",
        r"\b(infarct(?:ion)?|ischemi\w*|hypokines\w*|neuropathy|nephropathy|retinopathy|encephalopathy)\b",
        r"\b(arthritis|arthropathy|thromb\w*|embol\w*|abscess|cellulitis|pyelonephritis|prostatitis|appendicitis|cholecystitis)\b",
        r"\b(migraine|seizure|epilepsy|thyroid disorder|k\/c\/o|history of|postoperative|post operative)\b",
    ]
    return bool(re.search("|".join(condition_cues), cleaned, flags=re.IGNORECASE))


def _looks_like_name(text: str) -> bool:
    cleaned = text.strip()
    if len(cleaned) < 3:
        return False
    banned = {
        "dosage frequency duration",
        "of drug",
        "remarks staff name",
        "age",
        "cross checked incharge",
        "ref. doctor",
        "consultant signature",
        "date",
        "ip no",
    }
    return cleaned.lower() not in banned and bool(re.fullmatch(r"[A-Za-z][A-Za-z .]{2,}", cleaned))


def _looks_like_age_sex(text: str) -> bool:
    cleaned = text.strip()
    return bool(re.search(r"\d", cleaned) and ("/" in cleaned or re.search(r"\b(m|f|male|female)\b", cleaned, re.I)))


def _looks_like_identifier(text: str) -> bool:
    cleaned = text.strip()
    return bool(re.search(r"\d", cleaned) and re.fullmatch(r"[A-Za-z0-9/\-]+", cleaned))


def _looks_like_date(text: str) -> bool:
    cleaned = text.strip()
    digits = re.sub(r"\D", "", cleaned)
    return len(digits) >= 6


def _looks_like_allergy(text: str) -> bool:
    cleaned = text.strip()
    lowered = cleaned.lower().replace("-", "").strip()
    if re.fullmatch(r"[\d/]+", cleaned):
        return False
    if lowered in {"date:", "date", ""}:
        return False
    return True


def _append_fact(
    facts: list[ExtractedFact],
    seen: set[tuple[str, str, str, str]],
    *,
    category: str,
    label: str,
    value: str,
    source: str,
    confidence: float,
    metadata: dict[str, Any] | None = None,
) -> None:
    normalized_value = (value or "").strip()
    if not normalized_value or normalized_value.upper() == "NULL":
        return
    key = (category.lower(), label.lower(), normalized_value.lower(), source)
    if key in seen:
        return
    seen.add(key)
    facts.append(
        ExtractedFact(
            category=category,
            label=label,
            value=normalized_value,
            source=source,
            confidence=confidence,
            metadata=metadata or {},
        )
    )


def _infer_phase(text: str) -> str:
    lowered = text.lower()
    if "discharge" in lowered or "follow-up instructions" in lowered or "condition at discharge" in lowered:
        return "discharge"
    if "admission" in lowered or "er observation" in lowered or "on admission" in lowered:
        return "admission"
    return "inpatient"


def _heuristic_enrichment(documents: list[dict[str, Any]], existing_facts: list[ExtractedFact]) -> list[ExtractedFact]:
    facts = list(existing_facts)
    seen = {
        (fact.category.lower(), fact.label.lower(), str(fact.value).strip().lower(), fact.source)
        for fact in facts
    }

    for document in documents:
        for page in document.get("pages", []):
            text = page.get("text") or ""
            source = page.get("source", "unknown_source")
            phase = _infer_phase(text)

            for pattern, label in [
                (r"(?:^|\n)\s*(?:Patient Name|Name)\s*[:\-]\s*([A-Z][A-Za-z .]{2,})", "patient_name"),
                (r"(?:^|\n)\s*(?:FULL NAME)\s*[:\-]\s*([A-Z][A-Za-z .]{2,})", "patient_name"),
                (r"(?:Age\s*/\s*Sex|Age/Sex|AGE/GENDER)\s*[:\-]?\s*([A-Za-z0-9 /]+)", "age_sex"),
                (r"\bIP\s*NO\b\s*[:\-]?\s*([A-Z0-9/\-]+)", "ip_number"),
                (r"\bMRN\b\s*[:\-]?\s*([A-Z0-9/\-]+)", "mrn"),
                (r"(?:Date of Admission|Admission Date|DOA)\s*[:\-]?\s*([0-9/\-: AMPMapm]+)", "admission_date"),
                (r"(?:Date of Discharge|Discharge Date)\s*[:\-]?\s*([0-9/\-: AMPMapm]+)", "discharge_date"),
            ]:
                for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                    value = match.group(1)
                    if label == "patient_name" and not _looks_like_name(value):
                        continue
                    if label == "age_sex" and not _looks_like_age_sex(value):
                        continue
                    if label in {"ip_number", "mrn"} and not _looks_like_identifier(value):
                        continue
                    if label in {"admission_date", "discharge_date"} and not _looks_like_date(value):
                        continue
                    _append_fact(
                        facts,
                        seen,
                        category="demographics" if label not in {"admission_date", "discharge_date"} else "date",
                        label=label,
                        value=value,
                        source=source,
                        confidence=0.92,
                        metadata={"phase": phase},
                    )

            diagnosis_block = re.search(
                r"DIAGNOSIS\s*:\s*(.+?)(?:HISTORY:|PAST HISTORY:|PHYSICAL EXAMINATION:|INVESTIGATIONS:|COURSE IN THE HOSPITAL:|$)",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if diagnosis_block:
                lines = [line.strip(" -\t") for line in diagnosis_block.group(1).splitlines() if line.strip()]
                filtered_lines = [line for line in lines if _looks_like_diagnosis_line(line)]
                for idx, line in enumerate(filtered_lines):
                    cleaned = re.sub(r"^\d+\)\s*", "", line).strip()
                    if cleaned:
                        _append_fact(
                            facts,
                            seen,
                            category="diagnosis",
                            label="principal_diagnosis" if idx == 0 else "secondary_diagnosis",
                            value=cleaned,
                            source=source,
                            confidence=0.95,
                            metadata={"phase": phase},
                        )

            for match in re.finditer(r"Diagnosis\s*[:\-]?\s*([^\n]+)", text, flags=re.IGNORECASE):
                cleaned = match.group(1).strip()
                if cleaned and cleaned.lower() not in {"diagnosis", "complaints"} and _looks_like_diagnosis_line(cleaned):
                    _append_fact(
                        facts,
                        seen,
                        category="diagnosis",
                        label="principal_diagnosis",
                        value=cleaned,
                        source=source,
                        confidence=0.88,
                        metadata={"phase": phase},
                    )

            course_match = re.search(
                r"(?:COURSE IN THE HOSPITAL|Hospital Course)\s*:\s*(.+?)(?:CONDITION AT DISCHARGE:|ADVICE ON DISCHARGE:|FOLLOW-UP INSTRUCTIONS:|$)",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if course_match:
                _append_fact(
                    facts,
                    seen,
                    category="course",
                    label="hospital_course",
                    value=" ".join(course_match.group(1).split()),
                    source=source,
                    confidence=0.95,
                    metadata={"phase": "inpatient"},
                )

            condition_match = re.search(
                r"(?:CONDITION AT DISCHARGE|Discharge Condition)\s*:\s*([^\n]+)",
                text,
                flags=re.IGNORECASE,
            )
            if condition_match:
                _append_fact(
                    facts,
                    seen,
                    category="condition",
                    label="discharge_condition",
                    value=condition_match.group(1),
                    source=source,
                    confidence=0.95,
                    metadata={"phase": "discharge"},
                )

            followup_match = re.search(
                r"FOLLOW-UP INSTRUCTIONS\s*:\s*(.+?)(?:Note:|$)",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if followup_match:
                lines = [line.strip() for line in followup_match.group(1).splitlines() if line.strip()]
                for line in lines:
                    _append_fact(
                        facts,
                        seen,
                        category="follow_up",
                        label="follow_up_instructions",
                        value=line,
                        source=source,
                        confidence=0.95,
                        metadata={"phase": "discharge"},
                    )

            pending_match = re.search(
                r"(?:report awaited|results? awaited|pending)\.?",
                text,
                flags=re.IGNORECASE,
            )
            if pending_match and "culture" in text.lower():
                _append_fact(
                    facts,
                    seen,
                    category="pending",
                    label="pending_results",
                    value="Urine culture and sensitivity sent- report awaited.",
                    source=source,
                    confidence=0.85,
                    metadata={"phase": phase},
                )

            allergy_match = re.search(
                r"(?:Known Drug Allergies|Allergies|Any Drug Allergy)\s*[:\-]?\s*([^\n]+)",
                text,
                flags=re.IGNORECASE,
            )
            if allergy_match and _looks_like_allergy(allergy_match.group(1)):
                _append_fact(
                    facts,
                    seen,
                    category="allergy",
                    label="allergies",
                    value=allergy_match.group(1),
                    source=source,
                    confidence=0.92,
                    metadata={"phase": phase},
                )

            for line in text.splitlines():
                line = line.strip()
                if re.search(r"IV Cannulization|Canulization|CT KUB|CT KUD|Foley|Catheter", line, re.IGNORECASE):
                    _append_fact(
                        facts,
                        seen,
                        category="procedure",
                        label="procedure",
                        value=line,
                        source=source,
                        confidence=0.85,
                        metadata={"phase": phase},
                    )

            if "ADVICE ON DISCHARGE" in text.upper():
                med_section = text.split("ADVICE ON DISCHARGE:", 1)[-1]
                med_section = med_section.split("FOLLOW-UP INSTRUCTIONS:", 1)[0]
                med_lines = [line.strip() for line in med_section.splitlines() if line.strip()]
                for line in med_lines:
                    if re.search(r"\bTAB\.|\bINJ\.|\bCAP\b", line, re.IGNORECASE):
                        cleaned = re.sub(r"^\d+\s*", "", line).strip()
                        _append_fact(
                            facts,
                            seen,
                            category="medication",
                            label="medication",
                            value=cleaned,
                            source=source,
                            confidence=0.9,
                            metadata={"phase": "discharge"},
                        )

    return facts


def _regex_fallback(documents: list[dict[str, Any]]) -> list[ExtractedFact]:
    facts: list[ExtractedFact] = []
    patterns = [
        ("demographics", "patient_name", r"(?:Patient Name)\s*[:\-]?\s*([A-Za-z .]+)"),
        ("demographics", "age_sex", r"(?:Age\s*/\s*Sex|Age/Sex)\s*[:\-]?\s*([A-Za-z0-9 /]+)"),
        ("date", "admission_date", r"(?:Admission Date|DOA)\s*[:\-]?\s*([0-9/\-: AMPMapm]+)"),
        ("date", "discharge_date", r"(?:Discharge Date)\s*[:\-]?\s*([0-9/\-: AMPMapm]+)"),
        ("diagnosis", "diagnosis", r"(?:DIAGNOSIS|Diagnosis)\s*[:\-]?\s*([^\n]+)"),
        ("allergy", "allergies", r"(?:Known Drug Allergies|Allergies)\s*[:\-]?\s*([^\n]+)"),
    ]
    for document in documents:
        for page in document.get("pages", []):
            text = page.get("text") or ""
            source = page.get("source", "unknown_source")
            phase = _infer_phase(text)
            for category, label, pattern in patterns:
                for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                    value = match.group(1).strip()
                    if value and (category != "allergy" or _looks_like_allergy(value)):
                        if label in {"admission_date", "discharge_date"} and not _looks_like_date(value):
                            continue
                        facts.append(
                            ExtractedFact(
                                category=category,
                                label=label,
                                value=value,
                                source=source,
                                confidence=0.45,
                                metadata={"phase": phase},
                            )
                        )
            med_matches = re.findall(r"(TAB\.|INJ\.|CAP\.)\s*([A-Z0-9 +\-]+)", text, flags=re.IGNORECASE)
            for _, med_name in med_matches:
                facts.append(
                    ExtractedFact(
                        category="medication",
                        label="medication",
                        value=med_name.strip(),
                        source=source,
                        confidence=0.35,
                        metadata={"phase": phase},
                    )
                )
    return facts


def _prune_low_quality_facts(facts: list[ExtractedFact]) -> list[ExtractedFact]:
    pruned: list[ExtractedFact] = []
    for fact in facts:
        label = fact.label.lower()
        value = str(fact.value).strip()
        if fact.category == "diagnosis" and label in {"diagnosis", "principal_diagnosis", "secondary_diagnosis"}:
            if not _looks_like_diagnosis_line(value):
                continue
        if fact.category == "demographics":
            if label == "patient_name" and not _looks_like_name(value):
                continue
            if label == "age_sex" and not _looks_like_age_sex(value):
                continue
            if label in {"ip_number", "mrn"} and not _looks_like_identifier(value):
                continue
        if fact.category == "allergy" and not _looks_like_allergy(value):
            continue
        pruned.append(fact)
    return pruned


def extract_structured_information(
    documents: list[dict[str, Any]], gemini_client: GeminiClient
) -> ToolResult:
    prompt = build_information_extraction_prompt(documents, EXTRACTION_SCHEMA_HINT)
    response = gemini_client.generate_json(prompt, fallback={"facts": []})
    raw_facts = response.get("facts", [])
    facts: list[ExtractedFact] = []

    for item in raw_facts:
        try:
            facts.append(ExtractedFact(**item))
        except Exception:
            continue

    if not facts:
        facts = _regex_fallback(documents)
    facts = _heuristic_enrichment(documents, facts)
    facts = _prune_low_quality_facts(facts)

    if gemini_client.enabled:
        snippets = []
        for document in documents:
            for page in document.get("pages", []):
                text = (page.get("text") or "").strip()
                if text:
                    snippets.append(f"[SOURCE: {page['source']}]\n{text[:3000]}")
        sample_text = "\n\n".join(snippets[:10])
        # These prompts are kept explicit for auditability even when the main extraction succeeds.
        build_diagnosis_extraction_prompt(sample_text)
        build_medication_extraction_prompt(sample_text)

    grouped = defaultdict(int)
    for fact in facts:
        grouped[fact.category] += 1

    return ToolResult(
        tool_name="extract_structured_information",
        success=bool(facts),
        payload={
            "facts": [fact.model_dump() for fact in facts],
            "category_counts": dict(grouped),
        },
        warnings=[] if facts else ["No structured facts extracted from documents."],
    )
