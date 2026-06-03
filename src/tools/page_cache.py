from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class PageTextCache:
    def __init__(self, cache_dir: str = ".cache/page_text", enabled: bool = False) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _fingerprint_pdf(self, pdf_path: Path) -> str:
        stat = pdf_path.stat()
        raw = f"{pdf_path.resolve()}::{stat.st_size}::{int(stat.st_mtime)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _page_cache_path(self, pdf_path: Path, page_number: int) -> Path:
        fingerprint = self._fingerprint_pdf(pdf_path)
        return self.cache_dir / f"{fingerprint}_page_{page_number}.json"

    def get(self, pdf_path: Path, page_number: int) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path = self._page_cache_path(pdf_path, page_number)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def set(
        self,
        pdf_path: Path,
        page_number: int,
        payload: dict[str, Any],
    ) -> None:
        if not self.enabled:
            return
        path = self._page_cache_path(pdf_path, page_number)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
