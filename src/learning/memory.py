from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_spaces(text: str) -> str:
    return " ".join(str(text).split()).strip()


def _normalize_medication_name(value: str) -> str:
    cleaned = _normalize_spaces(value).upper()
    for prefix in ("TAB. ", "TAB ", "TABLET ", "INJ. ", "INJ ", "CAP. ", "CAP "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    return _normalize_spaces(cleaned)


def _normalize_procedure_value(value: str) -> str:
    cleaned = _normalize_spaces(value).lower()
    cleaned = cleaned.lstrip("-*>→ ").strip()
    return cleaned


@dataclass
class CorrectionMemory:
    version: int = 1
    patterns: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_updated: str = ""
    total_reviews: int = 0

    @classmethod
    def load(cls, path: Path) -> "CorrectionMemory":
        if not path.exists():
            return cls(last_updated=_utc_now())
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return cls(last_updated=_utc_now())
        patterns = data.get("patterns", {})
        return cls(
            version=int(data.get("version", 1)),
            patterns=patterns if isinstance(patterns, dict) else {},
            last_updated=str(data.get("last_updated", _utc_now())),
            total_reviews=int(data.get("total_reviews", 0)),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "patterns": self.patterns,
            "last_updated": self.last_updated or _utc_now(),
            "total_reviews": self.total_reviews,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _ensure_pattern(self, name: str) -> dict[str, Any]:
        pattern = self.patterns.setdefault(
            name,
            {
                "count": 0,
                "examples": [],
                "fields": [],
                "last_seen": "",
            },
        )
        if "examples" not in pattern or not isinstance(pattern["examples"], list):
            pattern["examples"] = []
        if "fields" not in pattern or not isinstance(pattern["fields"], list):
            pattern["fields"] = []
        return pattern

    def record(self, pattern_name: str, *, field: str, before: Any, after: Any) -> None:
        pattern = self._ensure_pattern(pattern_name)
        pattern["count"] = int(pattern.get("count", 0)) + 1
        if field not in pattern["fields"]:
            pattern["fields"].append(field)
        example = {
            "field": field,
            "before": before,
            "after": after,
        }
        pattern["examples"].append(example)
        pattern["examples"] = pattern["examples"][-5:]
        pattern["last_seen"] = _utc_now()
        self.last_updated = pattern["last_seen"]

    def bump_review_counter(self) -> None:
        self.total_reviews += 1
        self.last_updated = _utc_now()

    def apply(self, summary: dict[str, Any]) -> dict[str, Any]:
        updated = deepcopy(summary)

        if "strip_medication_prefix" in self.patterns:
            self._apply_medication_normalization(updated)
        if "dedupe_list_entries" in self.patterns:
            self._apply_list_deduplication(updated)
        if "filter_procedure_noise" in self.patterns:
            self._apply_procedure_filter(updated)
        if "normalize_followup_whitespace" in self.patterns:
            self._apply_followup_normalization(updated)
        if "normalize_hospital_course" in self.patterns:
            self._apply_hospital_course_normalization(updated)
        if "dedupe_secondary_diagnoses" in self.patterns:
            self._apply_secondary_diagnosis_cleanup(updated)

        return updated

    def _apply_medication_normalization(self, summary: dict[str, Any]) -> None:
        for field in ("discharge_medications", "medication_changes"):
            if field not in summary:
                continue
            value = summary.get(field, {}).get("value")
            if field == "discharge_medications" and isinstance(value, list):
                normalized: list[dict[str, Any]] = []
                seen: set[str] = set()
                for item in value:
                    if not isinstance(item, dict):
                        continue
                    name = _normalize_medication_name(str(item.get("name", "")))
                    if not name or name in seen:
                        continue
                    seen.add(name)
                    new_item = dict(item)
                    new_item["name"] = name
                    normalized.append(new_item)
                summary[field]["value"] = normalized
            elif field == "medication_changes" and isinstance(value, list):
                normalized_changes: list[dict[str, Any]] = []
                seen_change: set[tuple[str, str, str, str]] = set()
                for item in value:
                    if not isinstance(item, dict):
                        continue
                    key = (
                        _normalize_medication_name(str(item.get("medication_name", ""))),
                        str(item.get("change_type", "")).strip().lower(),
                        _normalize_medication_name(str(item.get("admission_details", ""))),
                        _normalize_medication_name(str(item.get("discharge_details", ""))),
                    )
                    if key in seen_change:
                        continue
                    seen_change.add(key)
                    new_item = dict(item)
                    new_item["medication_name"] = _normalize_medication_name(str(item.get("medication_name", "")))
                    new_item["admission_details"] = _normalize_medication_name(str(item.get("admission_details", "")))
                    new_item["discharge_details"] = _normalize_medication_name(str(item.get("discharge_details", "")))
                    normalized_changes.append(new_item)
                summary[field]["value"] = normalized_changes

    def _apply_list_deduplication(self, summary: dict[str, Any]) -> None:
        for field in ("secondary_diagnoses", "procedures", "pending_results"):
            field_node = summary.get(field)
            if not isinstance(field_node, dict):
                continue
            value = field_node.get("value")
            if not isinstance(value, list):
                continue
            deduped: list[Any] = []
            seen: set[str] = set()
            for item in value:
                key = _normalize_spaces(str(item)).lower()
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(item)
            field_node["value"] = deduped

    def _apply_procedure_filter(self, summary: dict[str, Any]) -> None:
        field_node = summary.get("procedures")
        if not isinstance(field_node, dict):
            return
        value = field_node.get("value")
        if not isinstance(value, list):
            return

        kept: list[str] = []
        seen: set[str] = set()
        for item in value:
            text = _normalize_spaces(str(item))
            lowered = text.lower()
            if self._procedure_is_noise(lowered):
                continue
            normalized = _normalize_procedure_value(text)
            if normalized in seen:
                continue
            seen.add(normalized)
            kept.append(text)
        field_node["value"] = kept

    def _apply_followup_normalization(self, summary: dict[str, Any]) -> None:
        field_node = summary.get("follow_up_instructions")
        if not isinstance(field_node, dict):
            return
        value = field_node.get("value")
        if isinstance(value, str):
            text = _normalize_spaces(value)
            parts = [part.strip() for part in text.split(".") if part.strip()]
            deduped: list[str] = []
            seen: set[str] = set()
            for part in parts:
                key = part.lower()
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(part)
            field_node["value"] = ". ".join(deduped).strip()

    def _apply_hospital_course_normalization(self, summary: dict[str, Any]) -> None:
        field_node = summary.get("hospital_course")
        if not isinstance(field_node, dict):
            return
        value = field_node.get("value")
        if isinstance(value, str):
            field_node["value"] = _normalize_spaces(value).rstrip(",;")

    def _apply_secondary_diagnosis_cleanup(self, summary: dict[str, Any]) -> None:
        field_node = summary.get("secondary_diagnoses")
        if not isinstance(field_node, dict):
            return
        value = field_node.get("value")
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
        field_node["value"] = cleaned

    def _procedure_is_noise(self, text: str) -> bool:
        noise_markers = [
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
            "plan, foley",
            "cancelled due to",
            "catheter care",
            "in advice foley",
            "ct kub plan",
            "ct kub cancelled",
            "c. s.t.",
            "report",
        ]
        return any(marker in text for marker in noise_markers)

    def _diagnosis_is_meaningful(self, text: str) -> bool:
        if not text:
            return False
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
