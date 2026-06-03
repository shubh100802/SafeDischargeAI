from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.agent.planner import Planner
from src.agent.state import AgentState, DocumentRecord
from src.models.schemas import (
    CONFLICT_VALUE,
    MISSING_VALUE,
    PENDING_VALUE,
    DischargeSummary,
    EvidenceValue,
    ExtractedFact,
    PatientDemographics,
    ReviewFlag,
    TraceEntry,
)
from src.tools.clinician_escalation import escalate_to_clinician
from src.tools.conflict_detector import detect_conflicts
from src.tools.gemini_client import GeminiClient
from src.tools.information_extractor import extract_structured_information
from src.tools.medication_reconciliation import medication_reconciliation
from src.tools.pdf_reader import read_patient_documents
from src.tools.safety_validator import safety_validator


class DischargeSummaryAgent:
    def __init__(
        self,
        patient_folder: str,
        max_iterations: int = 10,
        use_cache: bool = False,
        refresh_cache: bool = False,
        debug: bool = False,
    ) -> None:
        self.state = AgentState(
            patient_folder=patient_folder,
            max_iterations=max_iterations,
            use_cache=use_cache,
            refresh_cache=refresh_cache,
            debug=debug,
        )
        self.planner = Planner()
        self.gemini_client = GeminiClient()

    def run(self) -> AgentState:
        self._validate_gemini_startup()
        while self.state.iteration < self.state.max_iterations:
            self.state.iteration += 1
            tool_name, reasoning = self.planner.choose_next_action(self.state)
            if tool_name == "stop":
                self._add_trace(reasoning, tool_name, {}, {"status": "stopped"}, "terminate")
                break
            result = self._execute(tool_name)
            next_tool, _ = self.planner.choose_next_action(self.state)
            self._add_trace(
                reasoning=reasoning,
                selected_tool=tool_name,
                tool_input={"patient_folder": self.state.patient_folder},
                tool_result=result,
                next_action=next_tool,
            )
        return self.state

    def _validate_gemini_startup(self) -> None:
        is_ready, message = self.gemini_client.validate_model_access()
        if is_ready:
            if "fallback" in message.lower():
                self.state.add_error(message)
            return
        self.state.add_error(message)
        self.state.open_flags.append(
            {
                "category": "gemini_startup",
                "message": message,
                "severity": "medium",
                "source": [],
                "resolution_status": "open",
            }
        )

    def _execute(self, tool_name: str) -> dict[str, Any]:
        if tool_name == "read_patient_documents":
            result = read_patient_documents(
                self.state.patient_folder,
                self.gemini_client,
                use_cache=self.state.use_cache,
                refresh_cache=self.state.refresh_cache,
                debug=self.state.debug,
            )
            self.state.documents = [DocumentRecord(**doc) for doc in result.payload.get("documents", [])]
            self.state.stats["ingestion"] = result.payload.get("ingestion_stats", {})
            self._collect_errors(result.errors)
            self.state.mark_tool_complete(tool_name)
            return result.model_dump()

        if tool_name == "extract_structured_information":
            result = extract_structured_information(
                [doc.model_dump() for doc in self.state.documents], self.gemini_client
            )
            self.state.facts = [ExtractedFact(**fact) for fact in result.payload.get("facts", [])]
            self._collect_errors(result.errors)
            self.state.mark_tool_complete(tool_name)
            return result.model_dump()

        if tool_name == "detect_conflicts":
            result = detect_conflicts([fact.model_dump() for fact in self.state.facts], self.gemini_client)
            self.state.conflicts = result.payload.get("conflicts", [])
            for conflict in self.state.conflicts:
                flag_result = escalate_to_clinician(
                    category="conflict",
                    message=conflict["description"],
                    severity="high",
                    source=conflict.get("sources", []),
                )
                self.state.open_flags.append(flag_result.payload["review_flag"])
            self.state.mark_tool_complete(tool_name)
            return result.model_dump()

        if tool_name == "medication_reconciliation":
            result = medication_reconciliation([fact.model_dump() for fact in self.state.facts])
            changes = result.payload.get("medication_changes", [])
            self.state.medication_changes = changes
            self.state.summary.medication_changes = self._evidence_from_value(
                changes,
                [src for change in changes for src in change.get("source", [])],
                "ok" if changes else "missing",
            )
            for change in changes:
                if change.get("requires_clinician_review"):
                    flag_result = escalate_to_clinician(
                        category="medication_reconciliation",
                        message=f"Medication change requires review: {change['medication_name']}",
                        severity="medium",
                        source=change.get("source", []),
                    )
                    self.state.open_flags.append(flag_result.payload["review_flag"])
            self.state.mark_tool_complete(tool_name)
            return result.model_dump()

        if tool_name == "compose_summary":
            self.state.summary = self._compose_summary()
            self.state.mark_tool_complete(tool_name)
            return {"tool_name": tool_name, "success": True, "payload": self.state.summary.model_dump()}

        if tool_name == "safety_validator":
            result = safety_validator(self.state.summary.model_dump())
            for issue in result.payload.get("issues", []):
                flag_result = escalate_to_clinician(
                    category="safety",
                    message=issue,
                    severity="high" if "conflict" in issue.lower() else "medium",
                )
                self.state.open_flags.append(flag_result.payload["review_flag"])
            deduped_flags = [
                flag for idx, flag in enumerate(self.state.open_flags) if flag not in self.state.open_flags[:idx]
            ]
            self.state.summary.clinician_review_flags = [
                flag if isinstance(flag, ReviewFlag) else ReviewFlag(**flag) for flag in deduped_flags
            ]
            self.state.mark_tool_complete(tool_name)
            return result.model_dump()

        return {"tool_name": tool_name, "success": False, "errors": [f"Unknown tool: {tool_name}"]}

    def _compose_summary(self) -> DischargeSummary:
        facts = [fact.model_dump() for fact in self.state.facts]
        summary = DischargeSummary()

        summary.patient_demographics = PatientDemographics(
            patient_name=self._pick_value(
                facts,
                "demographics",
                {"patient_name", "full name", "name"},
            ),
            age=self._pick_demographic_component(facts, "age"),
            sex=self._pick_demographic_component(facts, "sex"),
            patient_identifier=self._pick_value(
                facts, "demographics", {"patient_identifier", "uhid", "ip_number", "ip no", "mrn"}
            ),
        )
        summary.admission_date = self._pick_value(
            facts,
            "date",
            {"admission_date", "date of admission", "doa"},
        )
        summary.discharge_date = self._pick_value(
            facts,
            "date",
            {"discharge_date", "date of discharge"},
        )
        summary.principal_diagnosis = self._pick_value(
            facts, "diagnosis", {"principal_diagnosis", "diagnosis", "er diagnosis", "admission diagnosis"}
        )
        summary.secondary_diagnoses = self._collect_values(
            facts, "diagnosis", {"secondary_diagnosis", "past history"}
        )
        summary.hospital_course = self._pick_value(
            facts, "course", {"hospital_course", "course", "hospital course"}
        )
        summary.procedures = self._collect_values(
            facts, "procedure", {"procedure", "procedures", "er procedure", "ct kud"}
        )
        summary.discharge_medications = self._collect_medications(facts, "discharge")
        summary.medication_changes = self._evidence_from_value(
            self.state.medication_changes,
            [src for change in self.state.medication_changes for src in change.get("source", [])],
            "ok" if self.state.medication_changes else "missing",
        )
        summary.allergies = self._pick_value(
            facts, "allergy", {"allergies", "known drug allergies", "any drug allergy"}
        )
        summary.follow_up_instructions = self._collect_text_block(
            facts, "follow_up", {"follow_up", "follow_up_instructions", "follow-up instructions"}
        )
        summary.pending_results = self._collect_values(
            facts, "pending", {"pending_results", "pending", "pending results"}
        )
        summary.discharge_condition = self._pick_value(
            facts, "condition", {"discharge_condition", "condition", "condition at discharge"}
        )

        self._apply_conflict_overrides(summary)
        self._validate_and_backfill_summary(summary, facts)
        self._ensure_required_defaults(summary)
        return summary

    def _pick_value(self, facts: list[dict[str, Any]], category: str, labels: set[str]) -> EvidenceValue:
        candidates = [
            fact
            for fact in facts
            if fact.get("category") == category and fact.get("label", "").lower() in labels
        ]
        if not candidates:
            return EvidenceValue(value=MISSING_VALUE, status="missing")
        ranked_candidates = sorted(candidates, key=self._fact_priority, reverse=True)
        values = {
            self._normalized_fact_value(candidate["value"], category)
            for candidate in ranked_candidates
            if candidate.get("value")
        }
        sources = [candidate["source"] for candidate in candidates]
        if len(values) > 1:
            return EvidenceValue(value=CONFLICT_VALUE, source=sources, status="conflict")
        candidate = ranked_candidates[0]
        return EvidenceValue(value=str(candidate["value"]).strip(), source=sources, status="ok")

    def _pick_demographic_component(self, facts: list[dict[str, Any]], component: str) -> EvidenceValue:
        age_sex = self._pick_value(facts, "demographics", {"age_sex", "age/gender"})
        if age_sex.status != "ok":
            return age_sex
        text = str(age_sex.value)
        if component == "age":
            age_value = text.split("/")[0].strip()
            return EvidenceValue(value=age_value, source=age_sex.source, status="ok")
        if component == "sex":
            return EvidenceValue(
                value=text.split("/")[-1].strip() if "/" in text else MISSING_VALUE,
                source=age_sex.source,
                status="ok" if "/" in text else "missing",
            )
        return EvidenceValue(value=MISSING_VALUE, status="missing")

    def _collect_values(self, facts: list[dict[str, Any]], category: str, labels: set[str]) -> EvidenceValue:
        candidates = [
            fact["value"]
            for fact in facts
            if fact.get("category") == category
            and fact.get("label", "").lower() in labels
            and fact.get("value")
        ]
        sources = [
            fact["source"]
            for fact in facts
            if fact.get("category") == category
            and fact.get("label", "").lower() in labels
            and fact.get("value")
        ]
        if not candidates:
            pending = category == "pending"
            return EvidenceValue(
                value=[PENDING_VALUE] if pending else [],
                source=[],
                status="pending" if pending else "missing",
            )
        if category == "procedure":
            filtered_candidates: list[str] = []
            filtered_sources: list[str] = []
            seen_normalized: set[str] = set()
            for fact in [
                fact
                for fact in facts
                if fact.get("category") == category
                and fact.get("label", "").lower() in labels
                and fact.get("value")
            ]:
                candidate = str(fact["value"]).strip()
                if not self._is_valid_procedure_entry(candidate):
                    continue
                normalized = self._normalize_procedure_entry(candidate)
                if normalized in seen_normalized:
                    continue
                seen_normalized.add(normalized)
                filtered_candidates.append(candidate)
                filtered_sources.append(fact["source"])
            if not filtered_candidates:
                return EvidenceValue(value=[], source=[], status="missing")
            return EvidenceValue(value=filtered_candidates, source=filtered_sources, status="ok")
        if category == "diagnosis":
            ranked_facts = sorted(
                [
                    fact
                    for fact in facts
                    if fact.get("category") == category
                    and fact.get("label", "").lower() in labels
                    and fact.get("value")
                    and self._is_clinically_meaningful_diagnosis(str(fact.get("value")))
                ],
                key=self._fact_priority,
                reverse=True,
            )
            if not ranked_facts:
                return EvidenceValue(value=[], source=[], status="missing")
            deduped_candidates: list[Any] = []
            deduped_sources: list[str] = []
            seen_normalized: set[str] = set()
            for fact in ranked_facts:
                candidate = fact["value"]
                normalized = str(self._normalized_fact_value(candidate, category)).strip().lower()
                if normalized in seen_normalized:
                    continue
                seen_normalized.add(normalized)
                deduped_candidates.append(candidate)
                deduped_sources.append(fact["source"])
            return EvidenceValue(value=deduped_candidates, source=deduped_sources, status="ok")
        deduped_candidates = []
        for candidate in candidates:
            normalized = self._normalized_fact_value(candidate, category)
            if normalized not in deduped_candidates:
                deduped_candidates.append(normalized if category == "allergy" else candidate)
        return EvidenceValue(value=deduped_candidates, source=sources, status="ok")

    def _collect_medications(self, facts: list[dict[str, Any]], phase: str) -> EvidenceValue:
        deduped: dict[str, dict[str, Any]] = {}
        for fact in facts:
            if fact.get("category") != "medication" or fact.get("metadata", {}).get("phase") != phase:
                continue
            value = str(fact.get("value", "")).strip()
            if not value:
                continue
            normalized = self._normalize_medication_name(value)
            entry = deduped.setdefault(
                normalized,
                {
                    "name": value,
                    "source": [],
                },
            )
            if value and len(value) > len(entry["name"]):
                entry["name"] = value
            source = fact.get("source")
            if source and source not in entry["source"]:
                entry["source"].append(source)
        meds = list(deduped.values())
        if not meds:
            return EvidenceValue(value=[], source=[], status="missing")
        return EvidenceValue(
            value=meds,
            source=[src for med in meds for src in med["source"]],
            status="ok",
        )

    def _collect_text_block(self, facts: list[dict[str, Any]], category: str, labels: set[str]) -> EvidenceValue:
        lines = [
            fact["value"]
            for fact in facts
            if fact.get("category") == category
            and fact.get("label", "").lower() in labels
            and fact.get("value")
        ]
        sources = [
            fact["source"]
            for fact in facts
            if fact.get("category") == category
            and fact.get("label", "").lower() in labels
            and fact.get("value")
        ]
        deduped_lines: list[str] = []
        for line in lines:
            if line not in deduped_lines:
                deduped_lines.append(line)
        if not deduped_lines:
            return EvidenceValue(value=MISSING_VALUE, status="missing")
        return EvidenceValue(value=" ".join(deduped_lines), source=sources, status="ok")

    def _normalize_medication_name(self, value: str) -> str:
        cleaned = " ".join(str(value).split()).upper()
        cleaned = re.sub(r"^(TAB\.?|TABLET|TAB|INJ\.?|INJ|CAP\.?|CAP)\s+", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _normalize_procedure_entry(self, value: str) -> str:
        cleaned = " ".join(str(value).split()).lower()
        cleaned = re.sub(r"^[\-\*>→]+\s*", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _is_valid_procedure_entry(self, value: str) -> bool:
        cleaned = " ".join(str(value).split()).strip()
        if not cleaned:
            return False
        lowered = cleaned.lower()
        noise_patterns = [
            r"^\(?yes(?:\s+yes)+\)?$",
            r"^\(?no(?:\s+no)+\)?$",
            r"\b(vital|bp|pulse|rr|spo2|temp|grbs|gcs|pain|sleep|bath|handover|monitor)\b",
            r"\b(nursing documentation|bed sores?|bed sore|side rounds|comfortable position|bed making|bowel opened)\b",
            r"\b(time|date|patient handed over|charge hand over|night duty|morning duty|evening duty)\b",
            r"\b(gloves prior to catheter|catheter and drainage tube always|indwelling catheter secured|is it still yes)\b",
            r"\b(regular prescription|drug\s+inj|drug\s+tab|drug\s+080|sep|gel)\b",
            r"\b(remarks|staff name|report awaited|bill paid|file is done|sample sent|sample received)\b",
            r"\b(temperature|tachycardia|tachypnea|tachypnia|comfortable|settled|orally safe)\b",
        ]
        if any(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in noise_patterns):
            return False
        procedure_cues = [
            r"\b(iv\s+canu?liz\w*|iv\s+infusion|foley'?s?\s+catheter\w*|catheteri[sz]ation)\b",
            r"\b(ct\s*kub|ct\s*kud|usg|echo|ecg|c\.?\s*s\.?\s*t\.?)\b",
            r"\b(urine\s*c\.?\s*/?\s*s\.?|cbc|abg|s\.?\s*crea|sodium|electrolyte)\b",
            r"\b(procedure|investigation|sent to lab|referred to|sample sent)\b",
            r"\b(catheter\s+care|indwelling catheter|bladder is empty|foley\b)\b",
        ]
        return bool(re.search("|".join(procedure_cues), lowered, flags=re.IGNORECASE))

    def _is_clinically_meaningful_diagnosis(self, value: str) -> bool:
        cleaned = " ".join(str(value).split()).strip()
        if not cleaned:
            return False
        lowered = cleaned.lower()
        if any(
            token in lowered
            for token in [
                "bp",
                "pulse",
                "rr",
                "spo2",
                "sao2",
                "gcs",
                "ml/hr",
                "mmhg",
                "bpm",
                "mg/dl",
                "mg ",
                "mcg",
                "tab",
                "tablet",
                "inj",
                "drug",
                "gel",
                "iv ",
                "infusion",
                "canul",
                "catheter",
                "foley",
                "ct kub",
                "ct kud",
                "usg",
                "echo",
                "ecg",
                "nursing",
                "handover",
                "monitor",
                "vital",
                "temperature",
                "time",
                "date",
            ]
        ):
            return False
        if re.fullmatch(r"(?:air|sep|gel|normal lv systolic function|ar/mr[-\s]?trivial|tr[-\s]?mild)", lowered):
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
                "mi",
                "nstemi",
                "stemi",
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

    def _evidence_from_value(self, value: Any, source: list[str], status: str) -> EvidenceValue:
        return EvidenceValue(value=value, source=source, status=status)

    def _fact_priority(self, fact: dict[str, Any]) -> tuple[int, float]:
        label = fact.get("label", "").lower()
        phase = fact.get("metadata", {}).get("phase", "unknown")
        phase_rank = {"discharge": 3, "admission": 2, "inpatient": 1, "unknown": 0}.get(phase, 0)
        label_rank = 0
        if "principal" in label or "condition at discharge" in label or "follow-up" in label:
            label_rank = 3
        elif "er diagnosis" in label or "hospital course" in label or "allerg" in label:
            label_rank = 2
        elif "admission diagnosis" in label or "date of admission" in label:
            label_rank = 1
        return (phase_rank + label_rank, float(fact.get("confidence", 0.0)))

    def _normalized_fact_value(self, value: Any, category: str) -> Any:
        text = str(value).strip()
        if category == "allergy":
            lowered = text.lower().replace("-", "").strip()
            if lowered in {"not known", "no", "none", "notknown"}:
                return "Not known"
        if category == "date":
            digits = "".join(ch for ch in text if ch.isdigit())
            if len(digits) >= 6:
                return digits
        return text

    def _find_field_evidence(self, facts: list[dict[str, Any]], field_name: str) -> list[dict[str, Any]]:
        mapping = {
            "patient_name": [("demographics", {"patient_name", "full name", "name"})],
            "age": [("demographics", {"age_sex", "age/gender"})],
            "sex": [("demographics", {"age_sex", "age/gender"})],
            "patient_identifier": [("demographics", {"patient_identifier", "uhid", "ip_number", "ip no", "mrn"})],
            "admission_date": [("date", {"admission_date", "date of admission", "doa"}), ("demographics", {"date of admission"})],
            "discharge_date": [("date", {"discharge_date", "date of discharge"}), ("demographics", {"date of discharge"})],
            "principal_diagnosis": [("diagnosis", {"principal_diagnosis", "er diagnosis", "admission diagnosis", "diagnosis"})],
            "secondary_diagnoses": [("diagnosis", {"secondary_diagnosis", "past history"})],
            "hospital_course": [("course", {"hospital_course", "hospital course", "course"})],
            "procedures": [("procedure", {"procedure", "procedures", "er procedure", "ct kud"})],
            "discharge_medications": [("medication", {"medication"})],
            "allergies": [("allergy", {"allergies", "known drug allergies", "any drug allergy"})],
            "follow_up_instructions": [("follow_up", {"follow_up", "follow_up_instructions", "follow-up instructions"})],
            "pending_results": [("pending", {"pending_results", "pending", "pending results"})],
            "discharge_condition": [("condition", {"discharge_condition", "condition", "condition at discharge"})],
        }
        evidence = []
        for category, labels in mapping.get(field_name, []):
            for fact in facts:
                if fact.get("category") == category and fact.get("label", "").lower() in labels:
                    evidence.append(fact)
        return sorted(evidence, key=self._fact_priority, reverse=True)

    def _find_medication_evidence(self, facts: list[dict[str, Any]], phase: str) -> list[dict[str, Any]]:
        evidence = [
            fact
            for fact in facts
            if fact.get("category") == "medication" and fact.get("metadata", {}).get("phase") == phase
        ]
        return sorted(evidence, key=self._fact_priority, reverse=True)

    def _find_medication_change_evidence(self) -> list[dict[str, Any]]:
        evidence: list[dict[str, Any]] = []
        for change in self.state.medication_changes:
            source_list = change.get("source", []) or []
            evidence.append(
                {
                    "category": "medication_change",
                    "label": "medication_change",
                    "value": change.get("discharge_details")
                    or change.get("medication_name")
                    or change.get("admission_details")
                    or "MISSING",
                    "source": source_list[0] if source_list else "",
                    "confidence": 0.85,
                    "metadata": {"phase": "reconciliation"},
                }
            )
        return evidence

    def _validate_and_backfill_summary(self, summary: DischargeSummary, facts: list[dict[str, Any]]) -> None:
        report: list[dict] = []
        field_accessors = {
            "patient_name": summary.patient_demographics.patient_name,
            "age": summary.patient_demographics.age,
            "sex": summary.patient_demographics.sex,
            "patient_identifier": summary.patient_demographics.patient_identifier,
            "admission_date": summary.admission_date,
            "discharge_date": summary.discharge_date,
            "principal_diagnosis": summary.principal_diagnosis,
            "secondary_diagnoses": summary.secondary_diagnoses,
            "hospital_course": summary.hospital_course,
            "procedures": summary.procedures,
            "allergies": summary.allergies,
            "follow_up_instructions": summary.follow_up_instructions,
            "pending_results": summary.pending_results,
            "discharge_condition": summary.discharge_condition,
        }

        for field_name, evidence_value in field_accessors.items():
            evidence = self._find_field_evidence(facts, field_name)
            found = bool(evidence)
            if evidence_value.status == "missing" and found:
                if field_name == "secondary_diagnoses":
                    filtered_evidence = [
                        item
                        for item in evidence
                        if self._is_clinically_meaningful_diagnosis(str(item["value"]))
                    ]
                    if filtered_evidence:
                        evidence_value.value = [item["value"] for item in filtered_evidence]
                        evidence_value.source = [item["source"] for item in filtered_evidence]
                    else:
                        evidence_value.value = []
                        evidence_value.source = []
                    evidence_value.status = "ok"
                elif field_name == "procedures":
                    evidence_value.value = [item["value"] for item in evidence]
                    evidence_value.source = [item["source"] for item in evidence]
                    evidence_value.status = "ok"
                elif field_name == "age":
                    text = str(evidence[0]["value"])
                    evidence_value.value = text.split("/")[0].strip()
                    evidence_value.source = [evidence[0]["source"]]
                    evidence_value.status = "ok"
                elif field_name == "sex":
                    text = str(evidence[0]["value"])
                    if "/" in text:
                        evidence_value.value = text.split("/")[-1].strip()
                        evidence_value.source = [evidence[0]["source"]]
                        evidence_value.status = "ok"
                else:
                    if len({item["value"] for item in evidence}) > 1 and field_name in {
                        "patient_name",
                        "patient_identifier",
                        "admission_date",
                        "discharge_date",
                        "principal_diagnosis",
                    }:
                        evidence_value.value = CONFLICT_VALUE
                        evidence_value.source = [item["source"] for item in evidence]
                        evidence_value.status = "conflict"
                    else:
                        evidence_value.value = self._normalized_fact_value(
                            evidence[0]["value"],
                            "allergy" if field_name == "allergies" else "date" if "date" in field_name else "",
                        )
                        evidence_value.source = [item["source"] for item in evidence]
                        evidence_value.status = "ok"

            report.append(
                {
                    "field": field_name,
                    "evidence_found": found,
                    "evidence_samples": [
                        {"value": item["value"], "source": item["source"], "label": item["label"]}
                        for item in evidence[:5]
                    ],
                    "final_status": evidence_value.status,
                    "final_value": evidence_value.value,
                    "reason": (
                        "field populated from extracted evidence"
                        if found and evidence_value.status == "ok"
                        else "conflicting evidence found"
                        if evidence_value.status == "conflict"
                        else "no matching extracted evidence found"
                    ),
                }
            )
        self.state.validation_report = report

    def _build_confidence_report(self) -> dict[str, Any]:
        facts = [fact.model_dump() for fact in self.state.facts]
        page_index = self._build_page_index()
        return {
            "patient_demographics": {
                "patient_name": self._confidence_entry(
                    field_name="patient_name",
                    evidence=self._find_field_evidence(facts, "patient_name"),
                    value=self.state.summary.patient_demographics.patient_name.value,
                    status=self.state.summary.patient_demographics.patient_name.status,
                    page_index=page_index,
                ),
                "age": self._confidence_entry(
                    field_name="age",
                    evidence=self._find_field_evidence(facts, "age"),
                    value=self.state.summary.patient_demographics.age.value,
                    status=self.state.summary.patient_demographics.age.status,
                    page_index=page_index,
                ),
                "sex": self._confidence_entry(
                    field_name="sex",
                    evidence=self._find_field_evidence(facts, "sex"),
                    value=self.state.summary.patient_demographics.sex.value,
                    status=self.state.summary.patient_demographics.sex.status,
                    page_index=page_index,
                ),
                "patient_identifier": self._confidence_entry(
                    field_name="patient_identifier",
                    evidence=self._find_field_evidence(facts, "patient_identifier"),
                    value=self.state.summary.patient_demographics.patient_identifier.value,
                    status=self.state.summary.patient_demographics.patient_identifier.status,
                    page_index=page_index,
                ),
            },
            "admission_date": self._confidence_entry(
                field_name="admission_date",
                evidence=self._find_field_evidence(facts, "admission_date"),
                value=self.state.summary.admission_date.value,
                status=self.state.summary.admission_date.status,
                page_index=page_index,
            ),
            "discharge_date": self._confidence_entry(
                field_name="discharge_date",
                evidence=self._find_field_evidence(facts, "discharge_date"),
                value=self.state.summary.discharge_date.value,
                status=self.state.summary.discharge_date.status,
                page_index=page_index,
            ),
            "principal_diagnosis": self._confidence_entry(
                field_name="principal_diagnosis",
                evidence=self._find_field_evidence(facts, "principal_diagnosis"),
                value=self.state.summary.principal_diagnosis.value,
                status=self.state.summary.principal_diagnosis.status,
                page_index=page_index,
            ),
            "secondary_diagnoses": self._confidence_entry(
                field_name="secondary_diagnoses",
                evidence=self._find_field_evidence(facts, "secondary_diagnoses"),
                value=self.state.summary.secondary_diagnoses.value,
                status=self.state.summary.secondary_diagnoses.status,
                page_index=page_index,
            ),
            "hospital_course": self._confidence_entry(
                field_name="hospital_course",
                evidence=self._find_field_evidence(facts, "hospital_course"),
                value=self.state.summary.hospital_course.value,
                status=self.state.summary.hospital_course.status,
                page_index=page_index,
            ),
            "procedures": self._confidence_entry(
                field_name="procedures",
                evidence=self._find_field_evidence(facts, "procedures"),
                value=self.state.summary.procedures.value,
                status=self.state.summary.procedures.status,
                page_index=page_index,
            ),
            "discharge_medications": self._confidence_entry(
                field_name="discharge_medications",
                evidence=self._find_medication_evidence(facts, phase="discharge"),
                value=self.state.summary.discharge_medications.value,
                status=self.state.summary.discharge_medications.status,
                page_index=page_index,
            ),
            "medication_changes": self._confidence_entry(
                field_name="medication_changes",
                evidence=self._find_medication_change_evidence(),
                value=self.state.summary.medication_changes.value,
                status=self.state.summary.medication_changes.status,
                page_index=page_index,
                inferred_from_reconciliation=True,
            ),
            "allergies": self._confidence_entry(
                field_name="allergies",
                evidence=self._find_field_evidence(facts, "allergies"),
                value=self.state.summary.allergies.value,
                status=self.state.summary.allergies.status,
                page_index=page_index,
            ),
            "follow_up_instructions": self._confidence_entry(
                field_name="follow_up_instructions",
                evidence=self._find_field_evidence(facts, "follow_up_instructions"),
                value=self.state.summary.follow_up_instructions.value,
                status=self.state.summary.follow_up_instructions.status,
                page_index=page_index,
            ),
            "pending_results": self._confidence_entry(
                field_name="pending_results",
                evidence=self._find_field_evidence(facts, "pending_results"),
                value=self.state.summary.pending_results.value,
                status=self.state.summary.pending_results.status,
                page_index=page_index,
            ),
            "discharge_condition": self._confidence_entry(
                field_name="discharge_condition",
                evidence=self._find_field_evidence(facts, "discharge_condition"),
                value=self.state.summary.discharge_condition.value,
                status=self.state.summary.discharge_condition.status,
                page_index=page_index,
            ),
        }

    def _build_page_index(self) -> dict[str, dict[str, Any]]:
        page_index: dict[str, dict[str, Any]] = {}
        for document in self.state.documents:
            for page in document.pages:
                page_index[page["source"]] = {
                    "page_number": page["page_number"],
                    "text": page.get("text", ""),
                    "extraction_method": self._normalize_method(page.get("extraction_method", "text")),
                }
        return page_index

    def _confidence_entry(
        self,
        *,
        field_name: str,
        evidence: list[dict[str, Any]],
        value: Any,
        status: str,
        page_index: dict[str, dict[str, Any]],
        inferred_from_reconciliation: bool = False,
    ) -> dict[str, Any]:
        evidence_pages: list[int] = []
        source_snippets: list[str] = []
        methods: list[str] = []
        normalized_values: list[str] = []

        for item in evidence:
            source = item.get("source", "")
            page_info = page_index.get(source)
            if not page_info:
                continue
            page_number = page_info["page_number"]
            if page_number not in evidence_pages:
                evidence_pages.append(page_number)
            methods.append(page_info["extraction_method"])
            snippet = self._build_source_snippet(
                page_text=page_info.get("text", ""),
                evidence_value=item.get("value", ""),
                label=item.get("label", ""),
                field_name=field_name,
            )
            if snippet and snippet not in source_snippets:
                source_snippets.append(snippet)
            normalized_values.append(self._normalize_confidence_value(item.get("value")))

        conflict = status == "conflict" or len({value for value in normalized_values if value}) > 1
        confidence = self._derive_confidence_label(
            evidence_count=len(evidence_pages),
            methods=methods,
            conflict=conflict,
            status=status,
            evidence_present=bool(evidence_pages),
            inferred_from_reconciliation=inferred_from_reconciliation,
        )
        method = "inferred from reconciliation" if inferred_from_reconciliation else self._dominant_method(methods)

        return {
            "value": value,
            "confidence": confidence,
            "evidence_pages": evidence_pages,
            "source_snippets": source_snippets,
            "conflict": conflict,
            "method": method,
        }

    def _derive_confidence_label(
        self,
        *,
        evidence_count: int,
        methods: list[str],
        conflict: bool,
        status: str,
        evidence_present: bool,
        inferred_from_reconciliation: bool,
    ) -> str:
        if not evidence_present or status == "missing":
            return "low"
        if conflict:
            return "low"

        support_score = min(1.0, evidence_count / 4.0)
        consistency_score = 1.0 if evidence_count <= 1 else 0.85
        quality_scores = [self._method_quality(method) for method in methods] or [0.0]
        quality_score = sum(quality_scores) / len(quality_scores)
        score = (0.4 * support_score) + (0.35 * consistency_score) + (0.25 * quality_score)
        if inferred_from_reconciliation:
            score = min(score, 0.7)
        if score >= 0.75:
            return "high"
        if score >= 0.45:
            return "medium"
        return "low"

    def _method_quality(self, method: str) -> float:
        normalized = self._normalize_method(method)
        if normalized == "text":
            return 1.0
        if normalized == "ocr":
            return 0.72
        if normalized == "inferred from reconciliation":
            return 0.85
        return 0.5

    def _dominant_method(self, methods: list[str]) -> str:
        normalized = [self._normalize_method(method) for method in methods if method]
        if not normalized:
            return "text"
        if "ocr" in normalized and "text" not in normalized:
            return "OCR"
        if "text" in normalized and "ocr" not in normalized:
            return "text"
        if "ocr" in normalized and "text" in normalized:
            return "OCR"
        return "text"

    def _normalize_method(self, method: str) -> str:
        lowered = str(method).lower()
        if "ocr" in lowered:
            return "ocr"
        if "text" in lowered:
            return "text"
        if "reconciliation" in lowered:
            return "inferred from reconciliation"
        return "text"

    def _normalize_confidence_value(self, value: Any) -> str:
        if isinstance(value, list):
            return "|".join(sorted(str(item).strip().lower() for item in value))
        if isinstance(value, dict):
            parts = []
            for key in sorted(value.keys()):
                parts.append(f"{key}:{self._normalize_confidence_value(value[key])}")
            return ";".join(parts)
        return str(value).strip().lower()

    def _build_source_snippet(
        self,
        *,
        page_text: str,
        evidence_value: Any,
        label: str,
        field_name: str,
    ) -> str:
        lines = [line.strip() for line in str(page_text).splitlines() if line.strip()]
        target = str(evidence_value).strip().lower()
        if target:
            for line in lines:
                if target in line.lower():
                    return line[:240]
        label_target = str(label).replace("_", " ").lower()
        if label_target:
            for line in lines:
                if label_target in line.lower():
                    return line[:240]
        if field_name == "hospital_course":
            for line in lines:
                if "course in the hospital" in line.lower() or "patient presented" in line.lower():
                    return line[:240]
        if field_name == "follow_up_instructions":
            for line in lines:
                if "follow-up instructions" in line.lower() or "review" in line.lower():
                    return line[:240]
        return (lines[0][:240] if lines else str(page_text)[:240]).strip()

    def _apply_conflict_overrides(self, summary: DischargeSummary) -> None:
        conflict_fields = {conflict["field_name"] for conflict in self.state.conflicts}
        mapping = {
            "patient_name": summary.patient_demographics.patient_name,
            "admission_date": summary.admission_date,
            "discharge_date": summary.discharge_date,
            "diagnosis": summary.principal_diagnosis,
            "allergies": summary.allergies,
        }
        for field_name, evidence in mapping.items():
            if field_name in conflict_fields:
                evidence.value = CONFLICT_VALUE
                evidence.status = "conflict"

    def _ensure_required_defaults(self, summary: DischargeSummary) -> None:
        required_evidence = [
            summary.patient_demographics.patient_name,
            summary.admission_date,
            summary.discharge_date,
            summary.principal_diagnosis,
            summary.hospital_course,
            summary.allergies,
            summary.follow_up_instructions,
            summary.discharge_condition,
        ]
        for evidence in required_evidence:
            if evidence.status == "missing":
                evidence.value = MISSING_VALUE
            elif evidence.status == "pending":
                evidence.value = PENDING_VALUE
            elif evidence.status == "conflict":
                evidence.value = CONFLICT_VALUE

    def _collect_errors(self, errors: list[str]) -> None:
        for error in errors:
            self.state.add_error(error)

    def _add_trace(
        self,
        reasoning: str,
        selected_tool: str,
        tool_input: dict[str, Any],
        tool_result: dict[str, Any],
        next_action: str,
    ) -> None:
        entry = TraceEntry(
            step=self.state.iteration,
            reasoning=reasoning,
            selected_tool=selected_tool,
            input=tool_input,
            result=tool_result,
            next_action=next_action,
        )
        self.state.trace.append(entry)

    def save_outputs(self, output_dir: str = "output") -> None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        summary_json_path = output_path / "discharge_summary.json"
        trace_json_path = output_path / "trace.json"
        markdown_path = output_path / "discharge_summary.md"
        stats_json_path = output_path / "run_stats.json"
        validation_report_path = output_path / "extraction_validation_report.json"
        confidence_report_path = output_path / "confidence_report.json"

        self.state.confidence_report = self._build_confidence_report()

        summary_json_path.write_text(
            json.dumps(self.state.summary.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        trace_json_path.write_text(
            json.dumps([entry.model_dump() for entry in self.state.trace], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        markdown_path.write_text(self._to_markdown(self.state.summary), encoding="utf-8")
        stats_json_path.write_text(
            json.dumps(self.runtime_stats(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        validation_report_path.write_text(
            json.dumps(self.state.validation_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        confidence_report_path.write_text(
            json.dumps(self.state.confidence_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def runtime_stats(self) -> dict[str, Any]:
        return {
            "gemini_requests_used": self.gemini_client.request_count,
            "gemini_model_used": self.gemini_client.active_model_name,
            "cache_enabled": self.state.use_cache,
            "refresh_cache": self.state.refresh_cache,
            "debug_enabled": self.state.debug,
            "ingestion": self.state.stats.get("ingestion", {}),
            "errors": self.state.errors,
        }

    def _to_markdown(self, summary: DischargeSummary) -> str:
        def render_evidence(title: str, evidence: EvidenceValue) -> str:
            source = ", ".join(evidence.source) if evidence.source else "No source captured"
            return f"## {title}\n- Value: {evidence.value}\n- Status: {evidence.status}\n- Source: {source}\n"

        sections = [
            "# Discharge Summary Draft",
            render_evidence("Patient Name", summary.patient_demographics.patient_name),
            render_evidence("Age", summary.patient_demographics.age),
            render_evidence("Sex", summary.patient_demographics.sex),
            render_evidence("Patient Identifier", summary.patient_demographics.patient_identifier),
            render_evidence("Admission Date", summary.admission_date),
            render_evidence("Discharge Date", summary.discharge_date),
            render_evidence("Principal Diagnosis", summary.principal_diagnosis),
            render_evidence("Secondary Diagnoses", summary.secondary_diagnoses),
            render_evidence("Hospital Course", summary.hospital_course),
            render_evidence("Procedures", summary.procedures),
            render_evidence("Discharge Medications", summary.discharge_medications),
            render_evidence("Medication Changes", summary.medication_changes),
            render_evidence("Allergies", summary.allergies),
            render_evidence("Follow Up Instructions", summary.follow_up_instructions),
            render_evidence("Pending Results", summary.pending_results),
            render_evidence("Discharge Condition", summary.discharge_condition),
            "## Clinician Review Flags",
        ]
        if summary.clinician_review_flags:
            sections.extend(
                [
                    f"- [{flag.severity}] {flag.category}: {flag.message} | Sources: {', '.join(flag.source) or 'N/A'}"
                    for flag in summary.clinician_review_flags
                ]
            )
        else:
            sections.append("- None")
        return "\n".join(sections) + "\n"
