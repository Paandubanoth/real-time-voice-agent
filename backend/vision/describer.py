"""Vision-language model: turns one keyframe into a structured scene description.

Only keyframes chosen by the KeyframeSelector reach this module, so the model is
called when the scene actually changed – not for every frame.

Providers (VLM_PROVIDER):
  gemini     – Google Gemini via the google-genai SDK (GEMINI_API_KEY), JSON schema
               enforced with `response_json_schema`, minimal thinking for latency.
  anthropic  – Claude via the anthropic SDK (ANTHROPIC_API_KEY), structured outputs.
  none       – run the rest of the vision pipeline without a model.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from typing import Protocol

from backend.config import VisionConfig
from backend.vision.visual_buffer import SceneDescription

log = logging.getLogger(__name__)

SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "One or two short sentences describing the scene."},
        "objects": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Distinct physical objects visible, short generic singular nouns (e.g. 'laptop').",
        },
        "main_object": {
            "type": "string",
            "description": "The object the person is holding or showing to the camera, else the most central object; '' if none.",
        },
        "activity": {"type": "string", "description": "What the person is doing, or '' if no person."},
        "visible_text": {"type": "string", "description": "Readable text in the frame, or ''."},
    },
    "required": ["summary", "objects", "main_object", "activity", "visible_text"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You describe webcam frames for a real-time voice assistant that will answer the user's spoken "
    "questions about what the camera sees. Be concrete and brief. Name objects with short, generic, "
    "singular nouns and reuse the same name for the same object across frames. If the user is holding "
    "or presenting something to the camera, that is the main object. The camera image is mirrored "
    "for the user, so avoid left/right claims. Do not speculate about identity of people."
)


class VisionDescriber(Protocol):
    name: str

    async def describe(self, jpeg: bytes, previous: SceneDescription | None) -> SceneDescription: ...


class DescriberError(RuntimeError):
    pass


class ClaudeDescriber:
    def __init__(self, cfg: VisionConfig) -> None:
        import anthropic  # imported lazily so the app runs without the SDK when vision is off

        self._anthropic = anthropic
        self.cfg = cfg
        self.name = f"anthropic:{cfg.vlm_model}"
        self.client = anthropic.AsyncAnthropic(timeout=cfg.vlm_timeout_s, max_retries=1)

    async def describe(self, jpeg: bytes, previous: SceneDescription | None) -> SceneDescription:
        hint = ""
        if previous is not None:
            hint = (
                f"\nPrevious frame objects (reuse these names if the same objects are still there): "
                f"{', '.join(previous.objects) or 'none'}."
            )
        try:
            response = await self.client.beta.messages.create(
                model=self.cfg.vlm_model,
                max_tokens=4096,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=SYSTEM_PROMPT,
                output_config={
                    "effort": self.cfg.vlm_effort,
                    "format": {"type": "json_schema", "schema": SCENE_SCHEMA},
                },
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": base64.standard_b64encode(jpeg).decode("ascii"),
                                },
                            },
                            {"type": "text", "text": "Describe this webcam frame." + hint},
                        ],
                    }
                ],
            )
        except self._anthropic.AuthenticationError as exc:
            raise DescriberError("invalid ANTHROPIC_API_KEY") from exc
        except self._anthropic.RateLimitError as exc:
            raise DescriberError("rate limited by the vision API") from exc
        except self._anthropic.APIStatusError as exc:
            raise DescriberError(f"vision API error {exc.status_code}: {exc.message}") from exc
        except self._anthropic.APIConnectionError as exc:
            raise DescriberError("cannot reach the vision API (network)") from exc

        if response.stop_reason == "refusal":
            raise DescriberError("the vision model declined to describe this frame")
        if response.stop_reason == "max_tokens":
            raise DescriberError("vision model response was cut off (max_tokens)")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if not text:
            raise DescriberError("vision model returned no text")
        try:
            return SceneDescription.from_dict(json.loads(text))
        except (ValueError, TypeError) as exc:
            raise DescriberError("vision model returned invalid JSON") from exc


class GeminiDescriber:
    def __init__(self, cfg: VisionConfig) -> None:
        from google import genai  # lazy import: only needed when this provider is selected
        from google.genai import errors, types

        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise DescriberError("VLM_PROVIDER=gemini but GEMINI_API_KEY is not set")
        self._errors, self._types = errors, types
        self.cfg = cfg
        self.model = cfg.gemini_model
        self.name = f"gemini:{self.model}"
        self.client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=int(cfg.vlm_timeout_s * 1000)),
        )
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_json_schema=SCENE_SCHEMA,
            temperature=0.2,
            max_output_tokens=1024,
            thinking_config=types.ThinkingConfig(thinking_level=cfg.gemini_thinking.upper()),
        )

    async def describe(self, jpeg: bytes, previous: SceneDescription | None) -> SceneDescription:
        hint = ""
        if previous is not None:
            hint = (
                f"\nPrevious frame objects (reuse these names if the same objects are still there): "
                f"{', '.join(previous.objects) or 'none'}."
            )
        contents = [
            self._types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
            "Describe this webcam frame." + hint,
        ]
        try:
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.model, contents=contents, config=self._config
                )
            except self._errors.ClientError as exc:
                if exc.code != 400 or "thinking" not in str(exc.message).lower():
                    raise
                # This model does not support the configured thinking level: use its default from now on.
                log.warning("%s does not accept thinking=%s; using the model default", self.model, self.cfg.gemini_thinking)
                self._config = self._config.model_copy(update={"thinking_config": None})
                response = await self.client.aio.models.generate_content(
                    model=self.model, contents=contents, config=self._config
                )
        except self._errors.ClientError as exc:
            if exc.code in (401, 403):
                raise DescriberError("invalid GEMINI_API_KEY (or no access to this model)") from exc
            if exc.code == 429:
                raise DescriberError("rate limited by the Gemini API") from exc
            raise DescriberError(f"Gemini API error {exc.code}: {exc.message}") from exc
        except self._errors.APIError as exc:
            raise DescriberError(f"Gemini API error {exc.code}: {exc.message}") from exc
        except (OSError, TimeoutError) as exc:
            raise DescriberError("cannot reach the Gemini API (network/timeout)") from exc

        cand = (response.candidates or [None])[0]
        reason = str(getattr(cand, "finish_reason", "") or "")
        if "SAFETY" in reason or "PROHIBITED" in reason or "BLOCK" in reason:
            raise DescriberError("the vision model declined to describe this frame")
        if "MAX_TOKENS" in reason:
            raise DescriberError("vision model response was cut off (max tokens)")
        text = response.text
        if not text:
            raise DescriberError("vision model returned no text")
        try:
            return SceneDescription.from_dict(json.loads(text))
        except (ValueError, TypeError) as exc:
            raise DescriberError("vision model returned invalid JSON") from exc


def build_describer(cfg: VisionConfig) -> VisionDescriber | None:
    provider = cfg.resolved_provider
    if provider in ("", "none"):
        log.warning("Vision model disabled (set GEMINI_API_KEY or ANTHROPIC_API_KEY in .env to enable scene descriptions).")
        return None
    if provider == "anthropic":
        try:
            d = ClaudeDescriber(cfg)
        except ImportError:
            log.error("VLM_PROVIDER=anthropic but the 'anthropic' package is not installed (pip install -r requirements.txt).")
            return None
        log.info("Vision model: %s (effort=%s)", d.name, cfg.vlm_effort)
        return d
    if provider == "gemini":
        try:
            d = GeminiDescriber(cfg)
        except ImportError:
            log.error("VLM_PROVIDER=gemini but 'google-genai' is not installed (pip install -r requirements.txt).")
            return None
        except DescriberError as exc:
            log.error("%s – vision model disabled.", exc)
            return None
        log.info("Vision model: %s (thinking=%s)", d.name, cfg.gemini_thinking)
        return d
    log.error("Unknown VLM_PROVIDER %r – vision model disabled.", provider)
    return None
