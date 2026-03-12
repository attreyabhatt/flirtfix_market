from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any


class GeminiError(RuntimeError):
    pass


@dataclass
class GeminiResponse:
    response_json: dict[str, Any]
    text: str


class GeminiClient:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-3.1-pro-preview",
        timeout_seconds: int = 180,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise GeminiError(
                "Missing Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) and retry."
            )
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.base_url = base_url.rstrip("/")

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.9,
    ) -> GeminiResponse:
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
            },
        }

        try:
            response_json = self._post_generate_content(payload)
        except GeminiError as exc:
            # Some preview endpoints can be picky about `systemInstruction`.
            if "systemInstruction" not in str(exc):
                raise
            fallback_payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}],
                    }
                ],
                "generationConfig": {"temperature": temperature},
            }
            response_json = self._post_generate_content(fallback_payload)

        text = self._extract_text(response_json)
        if not text.strip():
            raise GeminiError("Gemini returned no text content in the response.")

        return GeminiResponse(response_json=response_json, text=text)

    def _post_generate_content(self, payload: dict[str, Any]) -> dict[str, Any]:
        endpoint = f"{self.base_url}/models/{self.model}:generateContent"
        query = urllib.parse.urlencode({"key": self.api_key})
        url = f"{endpoint}?{query}"
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise GeminiError(f"Gemini HTTP {exc.code}: {details}") from exc
        except urllib.error.URLError as exc:
            raise GeminiError(f"Gemini connection error: {exc}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise GeminiError(
                f"Gemini request timed out after {self.timeout_seconds}s. "
                "Retrying may succeed; if this keeps happening, reduce prompt size or increase timeout."
            ) from exc

    @staticmethod
    def _extract_text(response_json: dict[str, Any]) -> str:
        chunks: list[str] = []
        for candidate in response_json.get("candidates", []):
            content = candidate.get("content") or {}
            for part in content.get("parts", []):
                text = part.get("text")
                if isinstance(text, str) and text:
                    chunks.append(text)
        return "\n".join(chunks).strip()
