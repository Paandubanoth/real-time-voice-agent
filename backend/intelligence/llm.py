"""Answer generation: Gemini, streamed piece by piece.

`stream()` is an async generator. The caller reads text pieces as they arrive
and can cancel at any time (e.g. the user kept speaking, or barge-in in
Phase 4); cancelling the task closes the HTTP stream.

Measured TTFT (time to first text) for a short spoken question with the text
visual context: ~410–740 ms (p50 ~560 ms) with gemini-3.5-flash-lite and minimal
thinking. Attaching the camera image adds ~450 ms, so the image is only sent
when no fresh scene description exists yet.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import AsyncIterator, Protocol

from backend.config import IntelligenceConfig

log = logging.getLogger(__name__)


@dataclass(slots=True)
class Message:
    role: str  # "user" | "assistant"
    text: str


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def stream(self, system: str, messages: list[Message], image_jpeg: bytes | None = None) -> AsyncIterator[str]: ...


class GeminiLLM:
    def __init__(self, cfg: IntelligenceConfig) -> None:
        from google import genai
        from google.genai import errors, types

        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set")
        self._errors, self._types = errors, types
        self.cfg = cfg
        self.model = cfg.llm_model
        self.name = f"gemini:{self.model}"
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(cfg.llm_timeout_s * 1000)))
        self._thinking = types.ThinkingConfig(thinking_level=cfg.llm_thinking.upper()) if cfg.llm_thinking else None

    def _config(self, system: str):
        return self._types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.5,
            max_output_tokens=self.cfg.llm_max_tokens,
            thinking_config=self._thinking,
        )

    def _contents(self, messages: list[Message], image_jpeg: bytes | None):
        t = self._types
        out = []
        for i, m in enumerate(messages):
            parts = [t.Part(text=m.text)]
            if image_jpeg is not None and i == len(messages) - 1:
                parts.insert(0, t.Part.from_bytes(data=image_jpeg, mime_type="image/jpeg"))
            out.append(t.Content(role="user" if m.role == "user" else "model", parts=parts))
        return out

    async def stream(self, system: str, messages: list[Message], image_jpeg: bytes | None = None) -> AsyncIterator[str]:
        contents = self._contents(messages, image_jpeg)
        try:
            try:
                it = await self.client.aio.models.generate_content_stream(
                    model=self.model, contents=contents, config=self._config(system))
            except self._errors.ClientError as exc:
                if exc.code != 400 or "thinking" not in str(exc.message).lower() or self._thinking is None:
                    raise
                log.warning("%s does not accept thinking=%s; using the model default", self.model, self.cfg.llm_thinking)
                self._thinking = None
                it = await self.client.aio.models.generate_content_stream(
                    model=self.model, contents=contents, config=self._config(system))
            async for chunk in it:
                text = chunk.text
                if text:
                    yield text
        except self._errors.ClientError as exc:
            if exc.code in (401, 403):
                raise LLMError("invalid GEMINI_API_KEY (or no access to this model)") from exc
            if exc.code == 429:
                raise LLMError("Gemini rate limit reached – wait a moment and ask again") from exc
            raise LLMError(f"Gemini error {exc.code}: {exc.message}") from exc
        except self._errors.APIError as exc:
            raise LLMError(f"Gemini error {exc.code}: {exc.message}") from exc
        except (OSError, TimeoutError) as exc:
            raise LLMError("cannot reach Gemini (network/timeout)") from exc


def build_llm(cfg: IntelligenceConfig) -> LLM | None:
    try:
        llm = GeminiLLM(cfg)
    except ImportError:
        log.error("google-genai is not installed (pip install -r requirements.txt) – answers disabled.")
        return None
    except LLMError as exc:
        log.warning("Answers disabled: %s. Add GEMINI_API_KEY to .env.", exc)
        return None
    log.info("Answer model: %s (thinking=%s)", llm.name, cfg.llm_thinking)
    return llm
