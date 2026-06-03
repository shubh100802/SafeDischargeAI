from __future__ import annotations

from copy import deepcopy
from typing import Any

from .memory import _normalize_spaces


class SimulatedDoctorReviewer:
    def review(self, summary: dict[str, Any]) -> dict[str, Any]:
        reviewed = deepcopy(summary)

        self._normalize_discharge_medications(reviewed)
        self._normalize_medication_changes(reviewed)
        self._clean_procedures(reviewed)
        self._normalize_follow_up(reviewed)
        self._normalize_hospital_course(reviewed)
        self._clean_secondary_diagnoses(reviewed)
        return reviewed

    def _normalize_discharge_medications(self, summary: dict[str, Any]) -> None:
        node = summary.get("discharge_medications")
        if not isinstance(node, dict) or node.get("status") != "ok":
            return
        value = node.get("value")
        if not isinstance(value, list):
            return
        cleaned: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, dict):
                continue
            name = self._normalize_med_name(str(item.get("name", "")))
            if not name or name in seen:
                continue
            seen.add(name)
            new_item = dict(item)
            new_item["name"] = name
            cleaned.append(new_item)
        node["value"] = cleaned

    def _normalize_medication_changes(self, summary: dict[str, Any]) -> None:
        node = summary.get("medication_changes")
        if not isinstance(node, dict) or node.get("status") != "ok":
            return
        value = node.get("value")
        if not isinstance(value, list):
            return
        cleaned: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, str]] = set()
        for item in value:
            if not isinstance(item, dict):
                continue
            key = (
                self._normalize_med_name(str(item.get("medication_name", ""))),
                str(item.get("change_type", "")).strip().lower(),
                self._normalize_med_name(str(item.get("admission_details", ""))),
                self._normalize_med_name(str(item.get("discharge_details", ""))),
            )
            if key in seen:
                continue
            seen.add(key)
            new_item = dict(item)
            new_item["medication_name"] = self._normalize_med_name(str(item.get("medication_name", "")))
            new_item["admission_details"] = self._normalize_med_name(str(item.get("admission_details", "")))
            new_item["discharge_details"] = self._normalize_med_name(str(item.get("discharge_details", "")))
            cleaned.append(new_item)
        node["value"] = cleaned

    def _clean_procedures(self, summary: dict[str, Any]) -> None:
        node = summary.get("procedures")
        if not isinstance(node, dict) or node.get("status") != "ok":
            return
        value = node.get("value")
        if not isinstance(value, list):
            return
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            text = _normalize_spaces(str(item))
            lowered = text.lower()
            if not self._procedure_is_meaningful(lowered):
                continue
            normalized = lowered.lstrip("-*>→ ").strip()
            if normalized in seen:
                continue
            seen.add(normalized)
            cleaned.append(text)
        node["value"] = cleaned

    def _normalize_follow_up(self, summary: dict[str, Any]) -> None:
        node = summary.get("follow_up_instructions")
        if not isinstance(node, dict) or node.get("status") != "ok":
            return
        value = node.get("value")
        if not isinstance(value, str):
            return
        text = _normalize_spaces(value)
        parts = [part.strip() for part in text.split(".") if part.strip()]
        seen: set[str] = set()
        cleaned: list[str] = []
        for part in parts:
            key = part.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(part)
        node["value"] = ". ".join(cleaned)

    def _normalize_hospital_course(self, summary: dict[str, Any]) -> None:
        node = summary.get("hospital_course")
        if not isinstance(node, dict) or node.get("status") != "ok":
            return
        value = node.get("value")
        if isinstance(value, str):
            node["value"] = _normalize_spaces(value).rstrip(",;")

    def _clean_secondary_diagnoses(self, summary: dict[str, Any]) -> None:
        node = summary.get("secondary_diagnoses")
        if not isinstance(node, dict) or node.get("status") != "ok":
            return
        value = node.get("value")
        if not isinstance(value, list):
            return
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            text = _normalize_spaces(str(item))
            if not self._diagnosis_is_meaningful(text):
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(text)
        node["value"] = cleaned

    def _normalize_med_name(self, value: str) -> str:
        cleaned = _normalize_spaces(value).upper()
        for prefix in ("TAB. ", "TAB ", "TABLET ", "INJ. ", "INJ ", "CAP. ", "CAP "):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                break
        return _normalize_spaces(cleaned)

    def _procedure_is_meaningful(self, text: str) -> bool:
        if not text:
            return False
        noise = [
            "vital",
            "bp",
            "pulse",
            "rr",
            "spo2",
            "temp",
            "grbs",
            "gcs",
            "pain",
            "sleep",
            "bath",
            "handover",
            "monitor",
            "nursing documentation",
            "bed sore",
            "bed sores",
            "comfortable position",
            "bed making",
            "bowel opened",
            "report awaited",
            "bill paid",
            "file is done",
            "sample sent",
            "sample received",
            "regular prescription",
            "drug inj",
            "drug tab",
            "drug 080",
            "sep",
            "gel",
            "yes yes",
            "no no",
            "plan, foley",
            "cancelled due to",
            "catheter care",
            "in advice foley",
            "ct kub plan",
            "ct kub cancelled",
            "c. s.t.",
            "report",
        ]
        if any(marker in text for marker in noise):
            return False
        keepers = [
            "iv canul",
            "iv cannul",
            "cannulization",
            "canulization",
            "catheterization",
            "foley",
            "ct kub",
            "ct kud",
            "usg",
            "echo",
            "ecg",
            "cbc",
            "abg",
            "urine c/s",
            "urine c.s.",
            "urine culture",
            "catheter",
            "bladder",
        ]
        return any(marker in text for marker in keepers)

    def _diagnosis_is_meaningful(self, text: str) -> bool:
        lowered = text.lower()
        if any(token in lowered for token in ("bp", "pulse", "rr", "spo2", "temp", "tab", "inj", "drug", "iv ", "ct kub")):
            return False
        cues = [
            "infection",
            "dehydration",
            "diarrh",
            "vomit",
            "gastroenteritis",
            "colitis",
            "uti",
            "dka",
            "shock",
            "fever",
            "renal",
            "stone",
            "diabetes",
            "hypertension",
            "anemia",
            "sepsis",
        ]
        return any(cue in lowered for cue in cues) or len(lowered.split()) <= 5
