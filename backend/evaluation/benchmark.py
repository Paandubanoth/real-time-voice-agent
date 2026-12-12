"""Benchmark statistics for answer latency (Phase 3).

Every answered question is logged to reports/turns.jsonl by the server, with:
  server_ms – milestones relative to the confirmed end of speech (server clock):
              asr_final, llm_first_token, first_piece, tts_first_chunk, first_audio_sent
              (negative = happened *before* the end was confirmed, thanks to the early start)
  client_ms – measured in the browser (browser clock):
              ttfab_ms          end of question confirmed -> first answer audio byte arrived
              first_audible_ms  ... -> first answer sound reaches the speakers (incl. output latency)
              ttfab_from_speech_ms  same as TTFAB, but from the moment the user actually stopped talking

    python -m backend.evaluation.benchmark              # summarise reports/turns.jsonl
    python -m backend.evaluation.benchmark other.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Iterable


def describe(values: Iterable[float]) -> dict[str, float] | None:
    v = sorted(float(x) for x in values if x is not None)
    if not v:
        return None
    p95 = v[min(len(v) - 1, max(0, round(0.95 * (len(v) - 1))))]
    return {
        "n": len(v),
        "mean": statistics.fmean(v),
        "median": statistics.median(v),
        "p95": p95,
        "min": v[0],
        "max": v[-1],
    }


def load_turns(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def fmt_row(name: str, d: dict[str, float] | None, unit: str = "ms") -> str:
    if d is None:
        return f"| {name} | – | – | – | – | – | – |"
    return (f"| {name} | {d['n']} | {d['mean']:.0f} | {d['median']:.0f} | {d['p95']:.0f} | "
            f"{d['min']:.0f} | {d['max']:.0f} |")


TABLE_HEAD = "| Metric (ms) | n | mean | median | p95 | min | max |\n|---|---|---|---|---|---|---|"


def summary_table(turns: list[dict]) -> str:
    ok = [t for t in turns if not t.get("error") and not t.get("cancelled") and t.get("answer")]
    c = lambda k: [t.get("client_ms", {}).get(k) for t in ok]  # noqa: E731
    s = lambda k: [t.get("server_ms", {}).get(k) for t in ok]  # noqa: E731
    rows = [
        fmt_row("**TTFAB** (end of question → first audio byte in browser)", describe(c("ttfab_ms"))),
        fmt_row("First audible sound (browser, incl. speaker latency)", describe(c("first_audible_ms"))),
        fmt_row("TTFAB from when the user actually stopped talking", describe(c("ttfab_from_speech_ms"))),
        fmt_row("Server: final transcript ready", describe(s("asr_final"))),
        fmt_row("Server: first LLM text", describe(s("llm_first_token"))),
        fmt_row("Server: first TTS audio chunk", describe(s("tts_first_chunk"))),
        fmt_row("Server: first audio sent", describe(s("first_audio_sent"))),
    ]
    return TABLE_HEAD + "\n" + "\n".join(rows)


def main(argv: list[str]) -> None:
    path = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[2] / "reports" / "turns.jsonl"
    turns = load_turns(path)
    if not turns:
        sys.exit(f"No turns in {path} yet – ask the assistant a few questions first.")
    ttfab = [t["client_ms"]["ttfab_ms"] for t in turns if t.get("client_ms", {}).get("ttfab_ms") is not None]
    print(f"{len(turns)} turns in {path}")
    print(summary_table(turns))
    if ttfab:
        under = sum(v < 500 for v in ttfab)
        print(f"\nTTFAB under 500 ms: {under}/{len(ttfab)} ({100 * under / len(ttfab):.0f} %)")


if __name__ == "__main__":
    main(sys.argv)
