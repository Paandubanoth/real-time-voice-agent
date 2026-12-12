# Real-Time Multimodal Voice Agent

A voice assistant in the browser that **listens** (microphone), **sees** (webcam) and, once Phase 3 is built,
**talks back** in under half a second. Built for the **Wipro Top Coder Challenge**:
*Real-Time Multimodal Voice Agent (Sub-500 ms Video-to-Speech Streaming)*.

| Phase | What it does | Status |
|---|---|---|
| 1 | Stream mic and camera to the server; detect when you start and stop speaking (VAD) | ✅ Done |
| 2 | Send only *important* camera frames to the AI; describe them; remember what was seen | ✅ Done |
| 3 | Speech → text → AI answer → voice, streaming, first sound in **< 500 ms** | ⏳ Next |
| 4 | Barge-in: interrupt the assistant while it talks, stop in **< 150 ms** | ⏳ Planned |

📄 **Other documents in this folder**

| File | What's inside |
|---|---|
| [HOW_TO_RUN.md](HOW_TO_RUN.md) | Step-by-step guide to run the app on **Windows, macOS and Linux** |
| [WORKDONE.md](WORKDONE.md) | Everything built so far, explained simply: the flow, the phases, problems and fixes, a glossary |
| [reports/phase2_vision_benchmark.md](reports/phase2_vision_benchmark.md) | Full Phase 2 benchmark results |

---

## Quick start

You need **Python 3.11+** and **Chrome**. Full guide: [HOW_TO_RUN.md](HOW_TO_RUN.md).

```bash
# 1. Get the code
git clone https://github.com/Paandubanoth/real-time-voice-agent.git
cd real-time-voice-agent

# 2. (optional, for AI descriptions) add your Gemini key
cp .env.example .env            # Windows: copy .env.example .env
#    then open .env and set  GEMINI_API_KEY=your-key   (free key: https://aistudio.google.com)

# 3. Start (same command on every system)
python run.py                   # macOS/Linux: python3 run.py
```

* The **first run** sets everything up by itself (creates `.venv`, installs libraries, downloads the speech model).
  It takes a few minutes, once.
* Chrome opens the app. Press **Start** and allow the camera and microphone.
* **Close the tab** and the server stops by itself about 5 seconds later.
* Shortcuts: `./start.command` (macOS/Linux) or double-click `start.bat` (Windows).

---

## How it works (big picture)

```
 BROWSER (frontend/)                                    SERVER (backend/, Python FastAPI)
 ───────────────────                                    ─────────────────────────────────
 Microphone ─► 16 kHz audio, 32 ms chunks ─┐            ┌─► Speech detection (Silero VAD)
                                           ├─ one ─────►┤      → "you started / stopped speaking"
 Webcam ─► JPEG frames (8 / 4 / 2 fps) ────┘ WebSocket  └─► Frame filter (OpenCV)
                                                               → only real scene changes = "keyframes"
                                                               → Gemini describes each keyframe
                                                               → visual memory (what is seen, what changed)
 Chat UI ◄─────── events + live stats ◄─────────────────────────┘
```

* **Why a server?** API keys must stay secret (never in browser code), and the AI tools run in Python.
* **Why WebSocket?** It stays open like a phone call, so audio and video can flow continuously both ways.
* **Why filter frames?** Sending every frame to the AI would be slow and expensive. We send only about 5 % of frames.

---

## Phase 1: Streaming ingestion and speech detection

**Goal:** get the mic and camera to the server in real time, and detect exactly when the user speaks.

1. **Audio:** the browser converts the mic sound to 16 kHz numbers and sends a chunk every **32 ms**
   (512 samples, the size the VAD model needs).
2. **Video:** the browser compresses camera frames to JPEG. If the network is busy, it skips a frame instead of
   building up a delay.
3. **One WebSocket for both:** each binary message starts with a small 13-byte header saying *audio or video*,
   a *sequence number* and the *capture time*.
4. **Bounded queues on the server:** audio (max ~2 s) and video (max 2 frames, newest wins). Delay can never grow
   without limit, and every dropped item is counted.
5. **Speech detection (VAD):** the **Silero VAD** model scores each 32 ms chunk from 0 to 1 ("is this speech?").
   A state machine turns the scores into clean events:

   | Rule | Value | Why |
   |---|---|---|
   | Speech score to start | > 0.5 | Counts as speech |
   | Score to stop | < 0.35 | Lower than start (hysteresis), so it doesn't flicker |
   | Speech needed to confirm a start | 160 ms | Ignores coughs and clicks |
   | Silence needed to confirm the end | 400 ms | Short pauses between words don't end your sentence |
   | Audio kept from before the start | 300 ms | The first word isn't cut off |

6. **Honest latency measurement:** each event carries the browser's own capture time back, so the browser measures
   the delay on **one clock**, with no error from clocks on different machines.

---

## Phase 2: Smart frame filtering and visual memory

**Goal:** give the AI an up-to-date picture of the scene while sending as few images as possible.

```
camera frame ─► decode (~2 ms) ─► analyse (~1.4 ms) ─► keyframe?
                                                        ├─ no (~95 %): skipped, reason counted
                                                        └─ yes: resize to 512 px ─► Gemini (~1.5 s, in background)
                                                                                     ─► JSON description
                                                                                     ─► visual memory ─► short text context
```

1. **Cheap analysis:** each frame is shrunk to 160 px, blurred and compared with the last keyframe, using
   *pixel change* (layout changed?) and a *colour histogram* (new things appeared?). Brightness is cancelled out,
   so lighting changes don't count.
2. **Keyframe selection:** when the scene changes, wait until it is **still for 0.4 s**, then keep the **sharpest**
   frame. A hand passing through, lighting flicker or a covered lens does **not** create a keyframe.
3. **Dynamic frame rate:** the server tells the browser to send **8 fps** while things change, **4 fps** normally,
   and **2 fps** after 4 s of no change.
4. **Fresh view when you speak:** when you start talking, the current frame is re-checked more sensitively, so the
   view is up to date by the time you finish your question.
5. **AI description (Gemini `gemini-3.5-flash-lite`):** each keyframe gets a fixed JSON answer: summary, objects,
   main object, activity and visible text. At most 1 call per second, and the newest keyframe wins. Errors never
   crash the app, and without a key everything else still works.
6. **Visual memory:** the current view, every object seen (with times) and a change log ("appeared: laptop ·
   disappeared: bottle"). It becomes a **short text** that the Phase 3 AI will read, which is much cheaper than
   sending images again.

**On screen:** the right panel shows **What the assistant sees** (description, object chips, keyframe thumbnails,
*Show the text context sent to the AI*) and **Vision pipeline** (frames filtered, fps, timings, tokens). A small scene
card appears in the chat whenever something changes.

---

## Results (all measured, nothing estimated by hand)

**Phase 1** (test client, localhost)

| What | Result |
|---|---|
| Audio chunks processed | 286 / 286 (0 lost) |
| VAD time per 32 ms chunk | about 1 ms |
| Speech event reaching the browser | 1–5 ms |
| End-of-speech confirmation | 384 ms (by design: the 400 ms silence rule) |

**Phase 2: synthetic test video** (24 s scripted scene with known answers, 10 runs with random camera noise)

| What | Result |
|---|---|
| Real scene changes caught | **40 / 40 (100 %)** |
| Wrong keyframes (flicker, passing hand, covered lens) | **0** |
| Frames filtered (not sent to AI) | **97.9 %** |
| Change → keyframe delay | 0.49 s average |
| Frames sent with dynamic fps vs fixed 8 fps | **56 %** |
| Image tokens: every frame → keyframes only | 787 k → 10 k (**−98.7 %**) |

**Phase 2: real webcam in Chrome, with Gemini**

| What | Result |
|---|---|
| Frames analysed → keyframes | 134 → 7 (**94.8 % filtered**) |
| Gemini calls / failures | 7 / 0 |
| Gemini response time (p50) | **1.55 s** (runs in the background, not while you wait) |
| Image tokens | 54,940 → 1,834 (**−96.7 %**) |
| Server time per frame (decode + analysis) | about 2.0 ms + 1.4 ms |

---

## Tests

```bash
# macOS/Linux                                   # Windows: use .venv\Scripts\python instead
.venv/bin/python -m pytest -q                   # 29 automatic tests (Phase 1 + 2), ~20 s
.venv/bin/python tools/vision_benchmark.py      # Phase 2 benchmark → reports/phase2_vision_benchmark.md
.venv/bin/python tools/ws_test_client.py tests/fixtures/speech_sample.wav --expect 2   # robot user (server must be running)
```

**Try it in the browser** (start the app, then press **Start**):

1. **Talk:** the top pill changes from *Listening* to *You're speaking*. When you stop, a voice bubble with a
   waveform and ▶ play button appears, showing "end detected after ~384 ms silence".
2. **Hold still:** *Vision pipeline → Capture rate* drops to **2 fps**, and the filter bar climbs above 90 %.
3. **Show an object** and hold it still: within about 0.5 s a keyframe appears. About 1.5 s later the description,
   object chips and a chat scene card appear.
4. **Wave your hand** across the camera: **no** new keyframe.
5. **Cover the lens:** counted as *dark*, with no keyframe.
6. **Swap objects:** one new keyframe, and the card says "appeared: … · disappeared: …".
7. Click **Show the text context sent to the AI** to see exactly what the Phase 3 AI will read.

---

## Project structure

```
run.py                      one-command launcher (setup + server + browser + auto-stop)
start.command / start.bat   shortcuts for macOS/Linux / Windows
requirements.txt            Python libraries      .env.example   settings template (copy to .env)
frontend/
  index.html, style.css     chat-style page
  app.js                    mic/camera capture, WebSocket, chat history, live stats
  audio-processor.js        mic → 16 kHz 32 ms chunks (AudioWorklet)
backend/
  main.py                   FastAPI server: /ws, /presence, /health, serves the page
  config.py                 all settings (read from .env)
  streaming/                protocol.py (message format), websocket_manager.py (one Session per user)
  ingestion/                audio_stream.py, video_stream.py, vad.py (Silero + state machine)
  vision/                   frame_processor.py (filter), vision_pipeline.py, describer.py (Gemini/Claude),
                            visual_buffer.py (visual memory)
  evaluation/               latency.py (timing stats), synthetic_video.py (test video with known answers)
tools/                      test client, test-audio maker, vision benchmark
tests/                      test_phase1.py (14 tests), test_phase2.py (15 tests)
reports/                    benchmark results
```

---

## Settings and API keys

* All settings live in **`.env`** (copy it from `.env.example`). The comments in that file explain every setting.
* The **API key stays on the server only**. It is never sent to the browser, and `.gitignore` keeps `.env` out of Git.
* AI provider: **Gemini** (default) or Claude as an alternative (`VLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY`).
* **Setup:** the assignment allows a "Docker-based **or** scripted setup". We use the scripted setup (`run.py`),
  which works on all three systems.

---

## Known limitations (so far)

* **Use headphones** for the demo. Loud speakers can leak the assistant's voice back into the mic. This matters
  from Phase 3 on.
* The frame-filter thresholds were tuned on synthetic video. In a very dark room, if you see extra keyframes, raise
  `VISION_CHANGE_PIXEL_FRAC` in `.env`; if small objects are missed, lower it.
* A very small object (like a coin) may not trigger a keyframe on its own. It is still caught by the more
  sensitive re-check when you start speaking.
* Object names come from the AI, and synonyms ("phone" / "smartphone") are not merged yet.
* Tested on macOS (Python 3.14). Windows and Linux use the same Python code, but haven't been tried on a real
  machine yet.
