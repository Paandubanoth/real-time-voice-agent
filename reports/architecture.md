# Architecture: Real-Time Multimodal Voice Agent

The diagrams below are written in **Mermaid**. GitHub draws them automatically. In VS Code, install the
*Markdown Preview Mermaid Support* extension and press **Cmd/Ctrl + Shift + V**.

Contents
1. [The whole system](#1-the-whole-system)
2. [Inside one session (server)](#2-inside-one-session-server)
3. [Phase 1: audio → speech detection](#3-phase-1-audio--speech-detection)
4. [Phase 2: camera → visual memory](#4-phase-2-camera--visual-memory)
5. [Phase 3: one question → spoken answer (timeline)](#5-phase-3-one-question--spoken-answer-timeline)
6. [Phase 4: barge-in (interrupting)](#6-phase-4-barge-in-interrupting)
7. [Where every piece lives (files)](#7-where-every-piece-lives-files)

---

## 1. The whole system

```mermaid
flowchart LR
    subgraph Browser["🖥️ BROWSER (frontend/)"]
        MIC["🎤 Microphone"] --> WORKLET["AudioWorklet<br/>16 kHz · 32 ms chunks"]
        CAM["📷 Webcam"] --> CANVAS["Canvas → JPEG<br/>8 / 4 / 2 fps"]
        UI["💬 Chat UI<br/>captions · answers · stats"]
        PLAYER["🔊 Player<br/>gap-free chunk playback"]
    end

    subgraph Server["🐍 PYTHON SERVER (backend/, FastAPI + asyncio)"]
        WS["WebSocket /ws<br/>one Session per user"]
        VAD["Phase 1<br/>Silero VAD"]
        VISION["Phase 2<br/>Frame filter + visual memory"]
        ASR["Phase 3<br/>Speech-to-text (local)"]
        PIPE["Phase 3<br/>Turn pipeline"]
        TTS["Phase 3<br/>Voice / TTS (local)"]
    end

    subgraph Cloud["☁️ CLOUD"]
        GEM_V["Gemini<br/>describes keyframes"]
        GEM_A["Gemini<br/>writes answers"]
    end

    WORKLET -- "binary: audio" --> WS
    CANVAS -- "binary: JPEG" --> WS
    WS --> VAD
    WS --> VISION
    VAD -- "speech audio" --> ASR
    VISION <--> GEM_V
    ASR --> PIPE
    VISION -- "visual context (text)" --> PIPE
    PIPE <--> GEM_A
    PIPE --> TTS
    TTS -- "binary: voice chunks" --> PLAYER
    WS -- "JSON events + stats" --> UI
```

**In words:** the browser sends microphone audio and camera frames over **one WebSocket**. The server detects
speech (Phase 1), keeps a short text memory of what the camera sees (Phase 2), and for each question turns
speech into text, asks Gemini, and streams the spoken answer back (Phase 3). The API key never leaves the server.

---

## 2. Inside one session (server)

Every browser connection gets its own `Session` (`backend/streaming/websocket_manager.py`). Its parts run
**at the same time** (asyncio tasks) and are joined by **bounded queues**, so a slow part never blocks a fast one.

```mermaid
flowchart TB
    RX["📥 Receive loop<br/>split audio / video / JSON"]

    RX -- "audio chunks" --> AQ[("Audio queue<br/>max 64 ≈ 2 s")]
    RX -- "JPEG frames" --> VQ[("Video queue<br/>max 2, newest wins")]
    RX -- "JSON control" --> CTRL["hello · ping · chat · stop · timings"]

    AQ --> AT["Audio task<br/>Silero VAD + state machine"]
    VQ --> VT["Video task<br/>decode → analyse → keyframe?"]
    VT --> VW["Vision worker<br/>1 Gemini call at a time"]

    AT -- "speech chunks · pause · end" --> TP["Turn pipeline<br/>ASR → LLM → TTS"]
    VW -- "visual memory" --> TP

    AT --> OUT[("Outbox queue<br/>max 256")]
    VW --> OUT
    TP --> OUT
    ST["Stats task (1/s)<br/>Level task (10/s)"] --> OUT
    OUT --> TX["📤 Sender<br/>the only writer to the socket"]
```

* **Bounded queues:** if one overflows, the **oldest** item is dropped and **counted**, so delay never grows without limit.
* **Video "newest wins":** for live video only the latest frame matters.
* **One sender:** only one task writes to the socket, so messages never get mixed up.

---

## 3. Phase 1: audio → speech detection

```mermaid
stateDiagram-v2
    [*] --> SILENCE
    SILENCE --> SPEECH: score > 0.5 for 160 ms<br/>(send speech_start)
    SPEECH --> SPEECH: short pause (< 400 ms)
    SPEECH --> PAUSED: score < 0.35 for 160 ms<br/>(Phase 3 early start)
    PAUSED --> SPEECH: you keep talking<br/>(early answer thrown away)
    PAUSED --> SILENCE: silence reaches 400 ms<br/>(send speech_end)
    SPEECH --> SILENCE: 30 s max length
```

* Every 32 ms chunk gets a **speech score** (0–1) from Silero VAD.
* **Hysteresis** (0.5 to start, 0.35 to stop) stops it from flickering.
* 300 ms of audio *before* the start is kept, so the first word isn't cut.

---

## 4. Phase 2: camera → visual memory

```mermaid
flowchart TD
    F["📷 New frame (JPEG)"] --> D["Decode ~2 ms"]
    D --> A["Analyse ~1.4 ms<br/>shrink to 160 px · gray · blur<br/>colour histogram · sharpness · brightness"]
    A --> DARK{"Too dark?"}
    DARK -- yes --> SKIP1["Skip: dark"]
    DARK -- no --> CMP{"Different from<br/>last keyframe?"}
    CMP -- "no" --> SKIP2["Skip: redundant"]
    CMP -- "yes" --> STILL{"Still for 0.4 s?"}
    STILL -- "not yet (moving)" --> SKIP3["Skip: motion / settling"]
    STILL -- "went back to old view" --> SKIP4["Skip: reverted<br/>(hand passed through)"]
    STILL -- "yes (or 2 s timeout)" --> KF["⭐ KEYFRAME<br/>sharpest still frame"]
    KF --> G["Gemini describes it<br/>JSON: summary, objects, main object…"]
    G --> MEM["🧠 Visual memory<br/>current view · objects seen · change log"]
    MEM --> CTX["Short text context<br/>(used by Phase 3 answers)"]

    A -. "scene changing / idle" .-> FPS["Tell browser: 8 / 4 / 2 fps"]
    SPK["You start speaking"] -. "re-check with lower thresholds" .-> CMP
```

Result: about **95–98% of frames are skipped**, every real change is caught, and Gemini sees only sharp, settled frames.

---

## 5. Phase 3: one question → spoken answer (timeline)

```mermaid
sequenceDiagram
    autonumber
    participant U as 🧑 You
    participant B as 🖥️ Browser
    participant S as 🐍 Server (Session)
    participant A as 📝 Speech-to-text (local)
    participant G as ☁️ Gemini
    participant T as 🔊 Voice / TTS (local)

    U->>B: speak "What am I holding?"
    loop every 32 ms while you talk
        B->>S: audio chunk
        S->>A: feed chunk (decoded on its own thread)
        A-->>B: live caption (every 300 ms)
    end
    Note over S: 160 ms of silence → EARLY START (held back)
    S->>A: transcript snapshot
    A-->>S: "What am I holding?"
    S->>G: question + last 8 Q&A + visual memory text
    G-->>S: first words "You're holding a smartphone,"
    S->>T: first piece (ends at comma)
    T-->>S: audio (~40–100 ms)
    Note over S: 400 ms of silence → end CONFIRMED → release everything
    S->>B: turn.start + text + 200 ms voice chunks
    B->>U: 🔊 plays chunk 1 while the rest is still being made
    G-->>S: rest of the answer
    S->>T: next sentence
    T-->>S: audio
    S->>B: more voice chunks (played back to back)
    B->>S: timings (TTFAB, first sound) → reports/turns.jsonl
```

**The pipeline in one line:**

```
speech ──► [ASR, while talking] ──► [Gemini streams text] ──► [cut into pieces] ──► [TTS per piece] ──► [200 ms chunks] ──► 🔊
                                       ▲ starts 160 ms into the pause, released at 400 ms
```

* **Every step overlaps** with the next one (pipelining): nothing waits for a full answer or a full audio file.
* **If you keep talking** after the 160 ms pause, the early answer is cancelled and nothing was ever sent.
* **Old audio can't play:** every voice chunk carries its turn number, and the browser drops chunks from old turns.
* **Echo guard:** a "question" that repeats the answer just spoken (speakers → mic) is ignored.

### Where the time goes (benchmark median, ms after the end is confirmed)

```mermaid
flowchart LR
    E["End of question<br/>confirmed<br/>0 ms"] --> T1["Transcript ready<br/>−127 ms<br/>(already done)"]
    T1 --> T2["Gemini first word<br/>843 ms<br/>⚠️ slowest step"]
    T2 --> T3["First piece ready<br/>~1008 ms"]
    T3 --> T4["First voice chunk sent<br/>1112 ms = TTFAB"]
```

---

## 6. Phase 4: barge-in (interrupting)

```mermaid
sequenceDiagram
    autonumber
    participant U as 🧑 You
    participant B as 🖥️ Browser (player)
    participant S as 🐍 Server (Session)
    participant G as ☁️ Gemini stream
    participant T as 🔊 Piper task

    Note over B,T: assistant is answering (thinking or speaking)
    U->>B: start talking over it
    B->>S: audio chunks (32 ms) – mic never stops
    Note over S: VAD confirms speech (160 ms) + an answer is running → BARGE-IN
    S-->>B: "barge_in" on the URGENT lane (overtakes queued audio)
    B->>B: stop all sound now · ignore old turn's chunks
    S->>S: delete the old answer's queued audio
    S-xG: cancel stream
    S-xT: cancel task
    S-->>B: barge_in.done (generation cancelled in ~3 ms)
    B->>S: barge_in.client (stopped in ~5 ms)
    Note over S: your words → transcript → new turn (memory: previous answer "interrupted")
```

```mermaid
flowchart LR
    Q["Outbox (one per user)"] --> U2["URGENT lane<br/>barge_in"]
    Q --> N["Normal lane<br/>events + voice chunks (tagged with turn)"]
    Q --> D["Droppable<br/>meters / stats"]
    U2 --> SEND["Sender → WebSocket<br/>urgent first"]
    N --> SEND
    D --> SEND
    X["Barge-in"] -. "purge voice of turn N" .-> N
```

---

## 7. Where every piece lives (files)

```mermaid
flowchart TB
    subgraph FE["frontend/"]
        f1["index.html · style.css<br/>chat page"]
        f2["app.js<br/>capture · WebSocket · chat · player · timings"]
        f3["audio-processor.js<br/>mic → 16 kHz chunks"]
    end
    subgraph BE["backend/"]
        b0["main.py · config.py · downloads.py"]
        subgraph ST["streaming/"]
            s1["protocol.py<br/>13-byte header"]
            s2["websocket_manager.py<br/>Session + tasks"]
            s3["pipeline.py<br/>turn pipeline + barge-in"]
            s4["outbox.py<br/>priority queue"]
        end
        subgraph IN["ingestion/ (Phase 1)"]
            i1["audio_stream.py"]
            i2["vad.py"]
            i3["video_stream.py"]
        end
        subgraph VI["vision/ (Phase 2)"]
            v1["frame_processor.py"]
            v2["vision_pipeline.py"]
            v3["describer.py"]
            v4["visual_buffer.py"]
        end
        subgraph AI["intelligence/ (Phase 3)"]
            a1["asr.py"]
            a2["llm.py"]
            a3["tts.py"]
            a4["context_manager.py"]
        end
        subgraph EV["evaluation/"]
            e1["latency.py · benchmark.py<br/>synthetic_video.py"]
        end
    end
    f2 <--> s2
    s2 --> i1 & i3
    i1 --> i2
    i3 --> v2
    v2 --> v1 & v3 & v4
    s2 --> s3 & s4
    s3 --> a1 & a2 & a3 & a4
```

| Layer | Files | Job |
|---|---|---|
| Browser | `frontend/*` | capture mic and camera, show the chat, play the answer, measure TTFAB |
| Connection | `streaming/protocol.py`, `websocket_manager.py` | one WebSocket; binary media + JSON events; bounded queues |
| Phase 1 | `ingestion/*` | audio chunks → Silero VAD → speech start / pause / end |
| Phase 2 | `vision/*` | frame filter → keyframes → Gemini description → visual memory |
| Phase 3 | `intelligence/*`, `streaming/pipeline.py` | ASR → context → Gemini (streaming) → pieces → TTS → voice chunks |
| Phase 4 | `streaming/pipeline.py`, `streaming/outbox.py`, `frontend/app.js` | barge-in: urgent stop, purge queued audio, cancel Gemini + Piper, drop stale chunks |
| Measurement | `evaluation/*`, `tools/*`, `tests/*` | timings, benchmarks, 57 automatic tests |
| Launcher | `run.py`, `start.command`, `start.bat` | one-command setup and start on any OS |
