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
import asyncio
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


class HedgedLLM:
    """Wraps an LLM to cut its slow tail and survive one-off errors.

    * If the first text has not arrived after `hedge_after_ms`, the same request is sent a second
      time and whichever stream produces text first is used; the other is cancelled.
    * If an attempt fails before producing any text (e.g. 503 "high demand"), the second attempt
      starts immediately instead (a retry).
    Only the winning stream is ever yielded, so the answer is never mixed.
    """

    def __init__(self, inner: LLM, hedge_after_ms: int) -> None:
        self.inner = inner
        self.name = inner.name
        self.hedge_after_s = hedge_after_ms / 1000
        self.counters = {"requests": 0, "hedges": 0, "hedge_wins": 0, "retries": 0}

    async def stream(self, system: str, messages: list[Message], image_jpeg: bytes | None = None) -> AsyncIterator[str]:
        self.counters["requests"] += 1
        queue: asyncio.Queue = asyncio.Queue()
        tasks: list[asyncio.Task] = []
        done_attempts: set[int] = set()
        last_error: Exception | None = None

        async def attempt(idx: int) -> None:
            try:
                async for piece in self.inner.stream(system, messages, image_jpeg):
                    await queue.put((idx, piece))
                await queue.put((idx, None))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # reported through the queue
                await queue.put((idx, exc))

        def start(idx: int) -> None:
            tasks.append(asyncio.create_task(attempt(idx)))

        start(0)
        winner: int | None = None
        try:
            while True:
                can_hedge = winner is None and len(tasks) == 1 and self.hedge_after_s > 0
                try:
                    idx, item = await asyncio.wait_for(queue.get(), self.hedge_after_s if can_hedge else None)
                except TimeoutError:
                    self.counters["hedges"] += 1
                    log.info("no text after %.0f ms – sending a hedged second request", self.hedge_after_s * 1000)
                    start(1)
                    continue
                if winner is None:
                    if isinstance(item, Exception) or item is None:
                        done_attempts.add(idx)
                        if isinstance(item, Exception):
                            last_error = item
                        if len(tasks) == 1:  # first attempt failed early: retry right away
                            self.counters["retries"] += 1
                            log.warning("answer request failed before any text (%s) – retrying once", item)
                            start(1)
                            continue
                        if len(done_attempts) == len(tasks):
                            if last_error is not None:
                                raise last_error
                            return
                        continue
                    winner = idx
                    if idx == 1:
                        self.counters["hedge_wins"] += 1
                    for i, t in enumerate(tasks):
                        if i != idx:
                            t.cancel()
                if idx != winner:
                    continue
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def build_llm(cfg: IntelligenceConfig) -> LLM | None:
    try:
        llm = GeminiLLM(cfg)
    except ImportError:
        log.error("google-genai is not installed (pip install -r requirements.txt) – answers disabled.")
        return None
    except LLMError as exc:
        log.warning("Answers disabled: %s. Add GEMINI_API_KEY to .env.", exc)
        return None
    log.info("Answer model: %s (thinking=%s, hedge after %d ms)", llm.name, cfg.llm_thinking, cfg.llm_hedge_after_ms)
    return HedgedLLM(llm, cfg.llm_hedge_after_ms) if cfg.llm_hedge_after_ms > 0 else llm
