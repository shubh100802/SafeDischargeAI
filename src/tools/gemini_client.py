from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv


load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
DEFAULT_GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")


class GeminiClient:
    def __init__(
        self,
        model_name: str = DEFAULT_GEMINI_MODEL,
        fallback_model_name: str = DEFAULT_GEMINI_FALLBACK_MODEL,
        retry_count: int = 3,
    ) -> None:
        self.model_name = model_name
        self.fallback_model_name = fallback_model_name
        self.retry_count = retry_count
        self._genai = None
        self._client = None
        self._active_model_name = ""
        self._enabled = False
        self._startup_error: str | None = None
        self.request_count = 0
        self._init_client()

    def _init_client(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            self._startup_error = (
                "Gemini API key not found. Set GEMINI_API_KEY to enable Gemini extraction and OCR."
            )
            return
        try:
            import google.generativeai as genai

            genai.configure(api_key=api_key)
            self._genai = genai
            self._select_available_model()
        except Exception as exc:
            self._startup_error = f"Failed to initialize Gemini client: {exc}"
            self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled and self._client is not None

    @property
    def active_model_name(self) -> str:
        return self._active_model_name or self.model_name

    @property
    def startup_error(self) -> str | None:
        return self._startup_error

    def validate_model_access(self) -> tuple[bool, str]:
        if self.enabled:
            if self.active_model_name == self.model_name:
                return True, f"Gemini model validated: {self.active_model_name}"
            return (
                True,
                f"Primary model unavailable; using fallback Gemini model: {self.active_model_name}",
            )
        return False, self._startup_error or "Gemini is disabled due to an unknown initialization error."

    def _select_available_model(self) -> None:
        if self._genai is None:
            self._startup_error = "Gemini SDK is not initialized."
            self._enabled = False
            return

        try:
            available_models = []
            for model in self._genai.list_models():
                supported_methods = getattr(model, "supported_generation_methods", []) or []
                if "generateContent" in supported_methods:
                    available_models.append(model.name.replace("models/", ""))
        except Exception as exc:
            self._startup_error = (
                f"Unable to verify Gemini model availability via list_models(): {exc}"
            )
            self._enabled = False
            return

        for candidate in [self.model_name, self.fallback_model_name]:
            if candidate in available_models:
                self._client = self._genai.GenerativeModel(candidate)
                self._active_model_name = candidate
                self._enabled = True
                if candidate != self.model_name:
                    self._startup_error = (
                        f"Primary Gemini model '{self.model_name}' was not available. "
                        f"Falling back to '{candidate}'."
                    )
                else:
                    self._startup_error = None
                return

        self._startup_error = (
            "No supported Gemini text-generation model was available. "
            f"Tried primary='{self.model_name}' and fallback='{self.fallback_model_name}'."
        )
        self._enabled = False

    def _swap_to_fallback_model(self, last_error: str | None) -> bool:
        if (
            not self._genai
            or not self.fallback_model_name
            or self.active_model_name == self.fallback_model_name
        ):
            return False
        try:
            self._client = self._genai.GenerativeModel(self.fallback_model_name)
            self._active_model_name = self.fallback_model_name
            self._enabled = True
            self._startup_error = (
                f"Primary Gemini model '{self.model_name}' failed during generation. "
                f"Switched to fallback model '{self.fallback_model_name}'. "
                f"Last error: {last_error or 'unknown error'}"
            )
            return True
        except Exception as exc:
            self._startup_error = (
                f"Primary Gemini model '{self.model_name}' failed and fallback model "
                f"'{self.fallback_model_name}' could not be initialized: {exc}"
            )
            self._enabled = False
            return False

    def _extract_retry_delay_seconds(self, error_message: str | None) -> float | None:
        if not error_message:
            return None
        match = re.search(r"(retry(?:\s+after)?|wait)(?:\D+)(\d+(?:\.\d+)?)", error_message, re.IGNORECASE)
        if match:
            return float(match.group(2))
        return None

    def _is_rate_limit_error(self, error_message: str | None) -> bool:
        if not error_message:
            return False
        lowered = error_message.lower()
        return "429" in lowered or "rate limit" in lowered or "resource exhausted" in lowered

    def _handle_retry_delay(self, error_message: str | None, attempt: int) -> None:
        if self._is_rate_limit_error(error_message):
            delay = self._extract_retry_delay_seconds(error_message) or min(30.0, 5.0 * attempt)
            time.sleep(delay)
            return
        time.sleep(0.8 * attempt)

    def _generate_content(self, payload: Any, generation_config: dict[str, Any] | None = None) -> Any:
        if not self.enabled:
            raise RuntimeError(self._startup_error or "Gemini is not enabled.")

        last_error = None
        for attempt in range(1, self.retry_count + 1):
            try:
                self.request_count += 1
                return self._client.generate_content(payload, generation_config=generation_config)
            except Exception as exc:
                last_error = str(exc)
                if attempt == 1 and self._swap_to_fallback_model(last_error):
                    continue
                self._handle_retry_delay(last_error, attempt)
        raise RuntimeError(
            f"Gemini request failed with model '{self.active_model_name}': {last_error or 'unknown error'}"
        )

    def generate_json(self, prompt: str, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
        fallback = fallback or {}
        if not self.enabled:
            fallback["_error"] = self._startup_error or "Gemini is not enabled."
            return fallback

        try:
            response = self._generate_content(
                prompt,
                generation_config={"response_mime_type": "application/json"},
            )
            text = getattr(response, "text", "") or ""
            return json.loads(text)
        except Exception as exc:
            fallback["_error"] = str(exc)
            return fallback

    def generate_text(self, prompt: str, fallback: str = "") -> str:
        if not self.enabled:
            return fallback or (self._startup_error or "Gemini is not enabled.")

        try:
            response = self._generate_content(prompt)
            return getattr(response, "text", "") or fallback
        except Exception as exc:
            return fallback or str(exc)

    def ocr_page_images(self, page_images: list[dict[str, Any]], mime_type: str = "image/png") -> list[str]:
        if not page_images or not self.enabled:
            return ["" for _ in page_images]

        prompt = (
            "You are extracting text from scanned clinical document pages. "
            "Return only visible text, page by page, in JSON. "
            "Do not summarize, infer, or merge pages. "
            "Return this shape exactly: "
            '{"pages":[{"page_number":1,"text":"..."}]}'
        )
        payload: list[Any] = [prompt]
        for page in page_images:
            payload.append(
                {
                    "mime_type": mime_type,
                    "data": page["image_bytes"],
                }
            )

        fallback = ["" for _ in page_images]
        try:
            response = self._generate_content(
                payload,
                generation_config={"response_mime_type": "application/json"},
            )
            text = getattr(response, "text", "") or ""
            parsed = json.loads(text)
            page_texts = [""] * len(page_images)
            for index, item in enumerate(parsed.get("pages", [])):
                if index < len(page_texts):
                    page_texts[index] = str(item.get("text", "")).strip()
            return page_texts
        except Exception:
            return fallback
