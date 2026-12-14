"""Central configuration, loaded from environment variables (optionally a .env file).

Every tunable lives here so modules never read os.environ directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines). Real env vars take precedence."""
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if value[:1] in ('"', "'") and value[0] in value[1:]:
            value = value[1 : value.index(value[0], 1)]  # quoted value, keep as-is
        else:
            value = value.split(" #", 1)[0].split("\t#", 1)[0].strip()  # drop inline comment
        os.environ.setdefault(key.strip(), value)


_load_dotenv(ROOT_DIR / ".env")


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16_000
    # Silero VAD v5 requires exactly 512 samples per inference at 16 kHz (32 ms).
    chunk_samples: int = 512
    # Bounded ingest queue: 64 chunks * 32 ms = ~2 s of audio before we start dropping.
    queue_max_chunks: int = field(default_factory=lambda: _env_int("AUDIO_QUEUE_MAX_CHUNKS", 64))

    @property
    def chunk_ms(self) -> float:
        return 1000.0 * self.chunk_samples / self.sample_rate


@dataclass(frozen=True)
class VADConfig:
    model_path: Path = field(
        default_factory=lambda: Path(os.environ.get("VAD_MODEL_PATH", ROOT_DIR / "models" / "silero_vad.onnx"))
    )
    # Speech probability needed to count a chunk as speech.
    threshold: float = field(default_factory=lambda: _env_float("VAD_THRESHOLD", 0.5))
    # Hysteresis: once in speech, a chunk only counts as silence below this.
    neg_threshold: float = field(default_factory=lambda: _env_float("VAD_NEG_THRESHOLD", 0.35))
    # Consecutive speech needed to confirm speech start (filters clicks / coughs).
    min_speech_ms: int = field(default_factory=lambda: _env_int("VAD_MIN_SPEECH_MS", 160))
    # Consecutive silence needed to declare end of utterance (end-of-turn hangover).
    min_silence_ms: int = field(default_factory=lambda: _env_int("VAD_MIN_SILENCE_MS", 400))
    # Audio kept from before the confirmed start so the first syllable is not clipped.
    pre_roll_ms: int = field(default_factory=lambda: _env_int("VAD_PRE_ROLL_MS", 300))
    # Hard cap on a single segment so memory stays bounded.
    max_speech_s: float = field(default_factory=lambda: _env_float("VAD_MAX_SPEECH_S", 30.0))


@dataclass(frozen=True)
class VideoConfig:
    # Latest-frame-wins: keep at most this many undecoded frames.
    queue_max_frames: int = field(default_factory=lambda: _env_int("VIDEO_QUEUE_MAX_FRAMES", 2))
    max_frame_bytes: int = 2 * 1024 * 1024


@dataclass(frozen=True)
class VisionConfig:
    # --- frame analysis (OpenCV) ---
    analysis_width: int = 160  # frames are compared at this width (cheap, noise-robust)
    pixel_delta: int = 25  # per-pixel intensity change that counts as "changed"
    # A scene change = this fraction of pixels changed OR colour-histogram distance above this.
    change_pixel_frac: float = field(default_factory=lambda: _env_float("VISION_CHANGE_PIXEL_FRAC", 0.10))
    change_hist: float = field(default_factory=lambda: _env_float("VISION_CHANGE_HIST", 0.20))
    # Lower thresholds used when a fresh frame is requested (e.g. the user starts speaking).
    refresh_pixel_frac: float = 0.04
    refresh_hist: float = 0.08
    # Frame-to-frame motion below this = camera/scene is still.
    settle_motion_frac: float = field(default_factory=lambda: _env_float("VISION_SETTLE_MOTION", 0.05))
    settle_ms: int = field(default_factory=lambda: _env_int("VISION_SETTLE_MS", 400))
    max_settle_wait_ms: int = field(default_factory=lambda: _env_int("VISION_MAX_WAIT_MS", 1200))  # take the sharpest frame anyway if motion never stops
    dark_mean: float = 12.0  # mean brightness below this = covered lens / no light
    # --- dynamic sampling (server tells the browser which capture rate to use) ---
    fps_idle: float = 2.0
    fps_normal: float = 4.0
    fps_active: float = 8.0
    idle_after_s: float = 4.0
    # --- visual memory ---
    keyframes_kept: int = 6
    changes_kept: int = 20
    vlm_image_width: int = 512  # resolution sent to the vision model
    thumb_width: int = 120
    # --- vision-language model ---
    # "gemini", "anthropic", "none", or "" = auto (whichever API key is set; Gemini first).
    vlm_provider: str = field(default_factory=lambda: os.environ.get("VLM_PROVIDER", "").strip().lower())
    vlm_model: str = field(default_factory=lambda: os.environ.get("VLM_MODEL", "claude-opus-5-5"))
    vlm_effort: str = field(default_factory=lambda: os.environ.get("VLM_EFFORT", "low"))
    vlm_min_interval_s: float = field(default_factory=lambda: _env_float("VLM_MIN_INTERVAL_S", 1.0))
    vlm_timeout_s: float = 20.0
    gemini_model: str = field(default_factory=lambda: os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    gemini_thinking: str = field(default_factory=lambda: os.environ.get("GEMINI_THINKING", "minimal"))

    @property
    def resolved_provider(self) -> str:
        if self.vlm_provider:
            return self.vlm_provider
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            return "gemini"
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return "anthropic"
        return "none"


@dataclass(frozen=True)
class IntelligenceConfig:
    # --- speech recognition (local, streaming: sherpa-onnx Zipformer transducer) ---
    asr_model: str = field(default_factory=lambda: os.environ.get(
        "ASR_MODEL", "sherpa-onnx-streaming-zipformer-en-2023-06-26"))
    # Final transcript (what the answer model receives): a more accurate non-streaming model run on
    # the whole utterance at the pause (~85 ms). The streaming model above is then only used for live
    # captions. parakeet (660 MB, most accurate) | whisper-base (160 MB) | moonshine-base | none
    asr_final_model: str = field(default_factory=lambda: os.environ.get("ASR_FINAL_MODEL", "parakeet").strip().lower())
    asr_threads: int = 2
    asr_partial_interval_ms: int = 300  # how often live captions are sent while you speak
    # --- answer model (Gemini, streaming) ---
    llm_model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite"))
    llm_thinking: str = field(default_factory=lambda: os.environ.get("LLM_THINKING", "minimal"))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 400))
    llm_timeout_s: float = 20.0
    history_turns: int = 8  # past question/answer pairs kept for follow-ups ("what is its purpose?")
    # Hedged request: if no text has arrived after this long, send the same request again and use
    # whichever answers first (cuts the slow tail of cloud latency). 0 = off.
    llm_hedge_after_ms: int = field(default_factory=lambda: _env_int("LLM_HEDGE_AFTER_MS", 750))
    # --- speech synthesis (local, Piper) ---
    tts_voice: str = field(default_factory=lambda: os.environ.get("TTS_VOICE", "en_US-lessac-medium"))
    tts_chunk_ms: int = 200  # audio is sent to the browser in pieces of this length
    # --- latency tricks ---
    # Start understanding + answering after this much silence, before the end of speech is
    # confirmed (VAD_MIN_SILENCE_MS). The answer is held back until the end is confirmed and
    # thrown away if you continue speaking.
    speculative: bool = field(default_factory=lambda: _env_bool("SPECULATIVE", True))
    pause_ms: int = field(default_factory=lambda: _env_int("PAUSE_MS", 160))
    # The first spoken piece may end at a comma once it has this many characters (faster first audio).
    first_chunk_min_chars: int = 24
    # A long first sentence without any comma is cut at a word boundary after this many characters.
    first_chunk_max_chars: int = 80
    # If the answer stream stalls this long after its first words, speak what has arrived instead
    # of waiting for a comma/full stop (Gemini sometimes pauses ~1 s after the first few words).
    first_piece_stall_ms: int = field(default_factory=lambda: _env_int("FIRST_PIECE_STALL_MS", 250))  # 0 = off
    # --- Phase 4: barge-in ---
    # When you start speaking while the assistant is answering (thinking or talking), stop it at once.
    barge_in: bool = field(default_factory=lambda: _env_bool("BARGE_IN", True))
    # If the browser does not report playback, assume the answer audio is still playing until
    # first audio sent + audio length + this margin.
    playback_margin_ms: int = 300


@dataclass(frozen=True)
class Settings:
    host: str = field(default_factory=lambda: os.environ.get("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))
    log_level: str = field(default_factory=lambda: os.environ.get("LOG_LEVEL", "INFO"))
    stats_interval_s: float = field(default_factory=lambda: _env_float("STATS_INTERVAL_S", 1.0))
    outbound_queue_max: int = 256
    # Set by run.py: stop the server once the last browser tab has been closed.
    auto_shutdown: bool = field(default_factory=lambda: _env_bool("AUTO_SHUTDOWN", False))
    # Grace period so a page reload does not kill the server.
    auto_shutdown_grace_s: float = field(default_factory=lambda: _env_float("AUTO_SHUTDOWN_GRACE_S", 5.0))
    # Save every detected speech segment as a WAV in recordings/ (for verifying capture quality).
    save_segments: bool = field(default_factory=lambda: _env_bool("SAVE_SEGMENTS", False))
    recordings_dir: Path = ROOT_DIR / "recordings"
    frontend_dir: Path = ROOT_DIR / "frontend"
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    intelligence: IntelligenceConfig = field(default_factory=IntelligenceConfig)
    models_dir: Path = ROOT_DIR / "models"
    # One line per answered question with all timings (input for tools/benchmark.py).
    turn_log: Path = field(default_factory=lambda: Path(os.environ.get("TURN_LOG", ROOT_DIR / "reports" / "turns.jsonl")))


settings = Settings()
