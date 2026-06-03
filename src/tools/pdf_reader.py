from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz

from src.agent.state import DocumentRecord
from src.models.schemas import ToolResult
from src.tools.gemini_client import GeminiClient
from src.tools.page_cache import PageTextCache

MIN_TEXT_LENGTH_FOR_OCR_SKIP = 40
OCR_BATCH_SIZE = 6


def _resolve_pdf_paths(input_path: str) -> tuple[list[Path], list[str]]:
    path = Path(input_path)
    if not path.exists():
        return [], [f"Input path not found: {path}"]

    if path.is_file():
        if path.suffix.lower() != ".pdf":
            return [], [f"Input file is not a PDF: {path}"]
        return [path], []

    if path.is_dir():
        pdf_paths = sorted(path.glob("*.pdf"))
        if not pdf_paths:
            return [], [f"No PDF files found in folder: {path}"]
        return pdf_paths, []

    return [], [f"Unsupported input path: {path}"]


def _debug_print(debug: bool, message: str) -> None:
    if debug:
        print(message)


def _prepare_page_image(page: fitz.Page) -> bytes:
    pixmap = page.get_pixmap(dpi=170)
    return pixmap.tobytes("png")


def _local_extract(page: fitz.Page) -> str:
    return page.get_text("text").strip()


def _cached_page_payload(
    page_number: int,
    source: str,
    cached_entry: dict[str, Any],
) -> dict[str, Any]:
    text = str(cached_entry.get("text", "") or "")
    method = str(cached_entry.get("method", "cache"))
    return {
        "page_number": page_number,
        "source": source,
        "text": text,
        "text_length": len(text),
        "extraction_method": f"{method}_cache" if not method.endswith("_cache") else method,
        "gemini_calls_used": 0,
    }


def _flush_ocr_batch(
    batch: list[dict[str, Any]],
    gemini_client: GeminiClient,
    cache: PageTextCache,
    record: DocumentRecord,
    warnings: list[str],
    debug: bool,
) -> None:
    if not batch:
        return

    request_count_before = gemini_client.request_count
    texts = gemini_client.ocr_page_images(batch)
    api_calls_used = gemini_client.request_count - request_count_before

    for index, item in enumerate(batch):
        ocr_text = texts[index].strip() if index < len(texts) else ""
        final_text = ocr_text or item["local_text"]
        method = "ocr_batch" if ocr_text else "text_fallback_after_ocr_failure"
        page_payload = {
            "page_number": item["page_number"],
            "source": item["source"],
            "text": final_text,
            "text_length": len(final_text),
            "extraction_method": method,
            "gemini_calls_used": api_calls_used if index == 0 else 0,
        }
        record.pages.append(page_payload)
        cache.set(
            item["pdf_path"],
            item["page_number"],
            {"text": final_text, "method": method},
        )
        _debug_print(
            debug,
            f"page={item['page_number']} method={method} api_calls_used={page_payload['gemini_calls_used']}",
        )
        if not final_text:
            warning = f"Empty extraction for {item['source']}"
            warnings.append(warning)
            record.read_errors.append(warning)


def read_patient_documents(
    patient_folder: str,
    gemini_client: GeminiClient,
    use_cache: bool = False,
    refresh_cache: bool = False,
    debug: bool = False,
) -> ToolResult:
    pdf_paths, resolution_errors = _resolve_pdf_paths(patient_folder)
    if resolution_errors:
        return ToolResult(
            tool_name="read_patient_documents",
            success=False,
            errors=resolution_errors,
        )

    cache = PageTextCache(enabled=use_cache)
    records: list[DocumentRecord] = []
    warnings: list[str] = []
    errors: list[str] = []
    total_local_pages = 0
    total_cached_pages = 0
    total_ocr_pages = 0

    for pdf_path in pdf_paths:
        record = DocumentRecord(file_name=pdf_path.name, file_path=str(pdf_path))
        try:
            doc = fitz.open(pdf_path)
            methods: set[str] = set()
            ocr_batch: list[dict[str, Any]] = []

            for page_index in range(doc.page_count):
                page_number = page_index + 1
                page_label = f"{pdf_path.stem}_Page_{page_number}"
                cached_entry = None if refresh_cache else cache.get(pdf_path, page_number)
                if cached_entry is not None:
                    page_payload = _cached_page_payload(page_number, page_label, cached_entry)
                    record.pages.append(page_payload)
                    methods.add(page_payload["extraction_method"])
                    total_cached_pages += 1
                    _debug_print(
                        debug,
                        f"page={page_number} method={page_payload['extraction_method']} api_calls_used=0",
                    )
                    continue

                page = doc.load_page(page_index)
                local_text = _local_extract(page)
                if len(local_text) >= MIN_TEXT_LENGTH_FOR_OCR_SKIP:
                    page_payload = {
                        "page_number": page_number,
                        "source": page_label,
                        "text": local_text,
                        "text_length": len(local_text),
                        "extraction_method": "text",
                        "gemini_calls_used": 0,
                    }
                    record.pages.append(page_payload)
                    methods.add("text")
                    total_local_pages += 1
                    cache.set(pdf_path, page_number, {"text": local_text, "method": "text"})
                    _debug_print(debug, f"page={page_number} method=text api_calls_used=0")
                    continue

                ocr_batch.append(
                    {
                        "pdf_path": pdf_path,
                        "page_number": page_number,
                        "source": page_label,
                        "image_bytes": _prepare_page_image(page),
                        "local_text": local_text,
                    }
                )
                total_ocr_pages += 1

                if len(ocr_batch) >= OCR_BATCH_SIZE:
                    _flush_ocr_batch(ocr_batch, gemini_client, cache, record, warnings, debug)
                    methods.add("ocr_batch")
                    ocr_batch = []

            if ocr_batch:
                _flush_ocr_batch(ocr_batch, gemini_client, cache, record, warnings, debug)
                methods.add("ocr_batch")

            record.pages.sort(key=lambda item: item["page_number"])
            if not methods and record.pages:
                methods = {page["extraction_method"] for page in record.pages}
            record.extraction_method = ",".join(sorted(methods))
        except Exception as exc:
            message = f"Failed to read {pdf_path.name}: {exc}"
            record.read_errors.append(message)
            errors.append(message)
        records.append(record)

    return ToolResult(
        tool_name="read_patient_documents",
        success=bool(records),
        payload={
            "documents": [record.model_dump() for record in records],
            "ingestion_stats": {
                "local_text_pages": total_local_pages,
                "cached_pages": total_cached_pages,
                "ocr_candidate_pages": total_ocr_pages,
                "gemini_requests_used": gemini_client.request_count,
                "ocr_batch_size": OCR_BATCH_SIZE,
                "ocr_threshold_chars": MIN_TEXT_LENGTH_FOR_OCR_SKIP,
                "refresh_cache": refresh_cache,
            },
        },
        errors=errors,
        warnings=warnings,
    )
