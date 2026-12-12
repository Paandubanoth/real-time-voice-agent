"""Phase 3: speech recognition, answer generation, speech synthesis, conversation memory."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from backend.config import Settings
from backend.intelligence.asr import ASRModel
from backend.intelligence.context_manager import ConversationStore
from backend.intelligence.llm import LLM, build_llm
from backend.intelligence.tts import TTSEngine

log = logging.getLogger(__name__)


@dataclass
class Intelligence:
    """Process-wide models shared by all sessions (each may be None if it failed to load)."""

    asr: ASRModel | None
    llm: LLM | None
    tts: TTSEngine | None
    conversations: ConversationStore


def load_intelligence(settings: Settings) -> Intelligence:
    """Blocking: downloads models on first run (~110 MB) and loads them."""
    cfg = settings.intelligence
    asr = tts = None
    try:
        asr = ASRModel(cfg, settings.models_dir, settings.audio.sample_rate)
        log.info("Speech recognition: %s", asr.name)
    except Exception:
        log.exception("Speech recognition failed to load – answers disabled")
    try:
        tts = TTSEngine(cfg, settings.models_dir)
        log.info("Voice: %s (%d Hz)", tts.name, tts.sample_rate)
    except Exception:
        log.exception("Voice (TTS) failed to load – answers will be text only")
    llm = build_llm(cfg)
    return Intelligence(asr, llm, tts, ConversationStore(max_turns=cfg.history_turns))
