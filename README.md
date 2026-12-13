# Real-Time Multimodal Voice Agent

A voice assistant in the browser that **listens** (microphone), **sees** (webcam) and **talks back** (voice),
aiming to start speaking in under half a second. Built for the **Wipro Top Coder Challenge**:
*Real-Time Multimodal Voice Agent (Sub-500 ms Video-to-Speech Streaming)*.

| Phase | What it does | Status |
|---|---|---|
| 1 | Stream mic and camera to the server; detect when you start and stop speaking (VAD) | ✅ Done |
| 2 | Send only *important* camera frames to the AI; describe them; remember what was seen | ✅ Done |
| 3 | Speech → text → AI answer → voice, streaming, first sound in **< 500 ms** | ✅ Built and tested · ⚠️ speed target not met with Gemini (median ~0.6–1.1 s, see below) |
| 4 | Barge-in: interrupt the assistant while it talks, stop in **< 150 ms** | ✅ Done · measured ~5 ms (20 / 20 under 150 ms) |

📄 **Other documents in this folder**

| File | What's inside |
|---|---|
| [HOW_TO_RUN.md](HOW_TO_RUN.md) | Step-by-step guide to run the app on **Windows, macOS and Linux** |
| [WORKDONE.md](WORKDONE.md) | Everything built so far, explained simply: the flow, the phases, problems and fixes, a glossary |
| [reports/architecture.md](reports/architecture.md) | Architecture flowcharts: whole system, session tasks, each phase, answer timeline |
| [reports/phase2_vision_benchmark.md](reports/phase2_vision_benchmark.md) | Full Phase 2 benchmark results |
| [reports/phase3_benchmark.md](reports/phase3_benchmark.md) | Phase 3 benchmark: 25 spoken questions, every timing |
| [reports/phase4_bargein_benchmark.md](reports/phase4_bargein_benchmark.md) | Phase 4 benchmark: 20 interruptions, every timing |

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

* The **first run** sets everything up by itself: it creates `.venv`, installs the libraries and downloads the
  speech models (~800 MB). This takes a few minutes, once.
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
                                                            ┌─► Speech-to-text while you talk (local)
                                                            ├─► Gemini answer (question + memory + what it sees)
 Speaker ◄── answer voice, 200 ms chunks ◄──────────────────┴─► Text-to-speech, sentence by sentence (local)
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
*Show the text context sent to the AI*) and **Vision pipeline** (frames filtered, fps, timings, tokens). One scene
card appears in the chat when you press Start. After that, changes are reported with your next answer.

---

## Phase 3: Spoken answers, streamed

**Goal:** answer every spoken question out loud and start speaking as soon as possible (target: first audio
byte in **< 500 ms** after the question ends).

```
you speak ──► speech-to-text WHILE you talk (local, ~5 ms left at the end)
                │ 160 ms of silence: start early (speculative)
                ▼
question + last 8 Q&A + camera memory ──► Gemini (streams text)
                                            │ first clause / each sentence
                                            ▼  (queue)
                                    text-to-speech, one piece at a time (local, ~40–100 ms)
                                            │ 200 ms audio chunks
                                            ▼
                                    browser plays chunk 1 while Gemini is still writing
```

1. **Speech recognition (ASR), two local models (no key):**
   * a streaming Zipformer model (73 MB) turns speech into words *while you talk*, for the **live captions**;
   * an accurate model, **NVIDIA Parakeet TDT 0.6B** (660 MB), makes the **final transcript** that Gemini answers.
     It runs at the 160 ms pause and needs ~85 ms. On 42 Indian-English test questions with noise, it cut word
     errors from **15.3 % to ~6 %**: "India vs Sri Lanka" instead of "India verses she lanca".
     `ASR_FINAL_MODEL=whisper-base` in `.env` is a lighter option (160 MB, 8 % errors).
2. **Context:** the answer model gets your question, the last 8 questions and answers (so "what is *its* purpose?"
   works), the Phase 2 visual memory as text, and "what changed since your last question". The camera image
   is attached only when the scene *really* changed and has no description yet, because the image adds ~450 ms.
3. **Streaming answer (Gemini `gemini-3.5-flash-lite`):** text arrives in pieces and is shown as it is typed.
4. **Incremental text processing:** the text is cut into speakable pieces. The first piece may end at a comma,
   so the first sound comes sooner; after that, whole sentences.
5. **Streaming speech (TTS):** a local Piper voice (`en_US-lessac-medium`, 22 kHz) turns each piece into audio
   in ~40–100 ms. The audio is sent in 200 ms chunks.
6. **Chunk-based playback:** the browser schedules each chunk right after the previous one, so the sound starts
   with the first chunk and has no gaps. Audio from an old answer is ignored (the turn id is in every chunk).
7. **Speculative early start:** the end of a question is only *confirmed* after 400 ms of silence. After 160 ms
   we already take the transcript and start Gemini, but **hold back** everything. If you keep talking, it is
   thrown away; if you really stopped, it is released at once. This hides about 150–250 ms.
8. **Echo guard:** if the mic hears the assistant's own voice (speakers, no headphones), that "question" is
   ignored instead of answered.
9. **Every question is answered,** including the same question asked again. A new question replaces an
   unfinished answer.
10. **Safety and speed extras:** the held early answer is only released if the **final transcript has the same
    words**. Early starts happen only when the words look like a finished question. If Gemini hasn't answered
    after 750 ms, a **second (hedged) request** is sent and the first one to reply wins; a "busy" error is
    retried at once. If Gemini **stalls** after its first words, those words are spoken instead of waiting.

**Measured for every answer:** final transcript, first AI text, first speakable piece, first voice chunk and
first audio sent (server); **TTFAB** and **first audible sound** (browser). Each answer is logged to
`reports/turns.jsonl`, and `python -m backend.evaluation.benchmark` summarises it.

---

## Phase 4: Barge-in (interrupt the assistant)

**Goal:** if you start talking while the assistant is answering, it stops at once (target **< 150 ms**),
throws away the rest of that answer and listens to you.

```
assistant is thinking or speaking
        │
you start talking ──► VAD confirms speech (160 ms, so coughs/clicks don't count)
        │
        ├─► 1. URGENT "barge_in" message overtakes everything queued → browser stops the sound instantly
        │       and ignores any later audio of that answer (every chunk carries its turn number)
        ├─► 2. that answer's audio still queued on the server is deleted
        ├─► 3. the Gemini stream and the Piper voice task are cancelled
        └─► 4. your words are already being transcribed → the next turn starts normally
```

1. **Continuous listening:** the microphone and speech detection never stop, even while the assistant talks.
2. **When it counts as an interruption:** you start speaking while an answer is still being written **or** still
   playing. The browser reports "playing" / "ended", so speaking *after* the answer ended is just a new question.
3. **Priority lane:** the server's outgoing queue (`streaming/outbox.py`) has an urgent lane, so the stop message
   never waits behind audio.
4. **No stale audio:** queued chunks of the cancelled answer are deleted on the server, and the browser drops any
   chunk with an old turn number.
5. **Memory:** the cut answer stays in the conversation, marked *interrupted*, so **"Stop. Give me only the short
   answer."** gets a one-sentence answer to the question you interrupted.
6. **Repeated interruptions** work without restarting, and answers never mix.
7. **Switch:** `BARGE_IN=0` in `.env` turns it off (then a new question replaces the answer only when it ends).

**Measured for every interruption:** cancellation time in the browser (speech confirmed → sound stopped),
server time to cancel the AI work, stale chunks (must be 0). Shown in the **Barge-in** tile and the Assistant panel.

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

**Phase 3: 25 spoken questions, real Gemini** (`tools/turn_benchmark.py`, full table in
[reports/phase3_benchmark.md](reports/phase3_benchmark.md))

| What (ms after the end of the question is confirmed) | median | p95 | min | max |
|---|---|---|---|---|
| **TTFAB** (first answer audio byte in the client) | **668** | 869 | 406 | 908 |
| Final transcript ready | **−129** (before the end) | 34 | −176 | 46 |
| Gemini's first text | 512 | 795 | 240 | 811 |
| First voice chunk ready | 666 | 868 | 403 | 906 |

* **TTFAB < 500 ms: 5 / 25. The target is not met.** Earlier runs the same day: medians 946 ms and 1113 ms,
  when Gemini was busier.
* Where the time goes: Gemini's time to its first word (median ~510 ms here, up to ~1.5 s in busier runs).
  Our own work after the first word arrives is ~130–155 ms (waiting for a speakable piece + the voice).
* **Optimisation round (A/B, back to back):** checking the early transcript, early starts only for
  complete-looking questions, **hedged Gemini requests** and **speaking the first words when Gemini stalls**.
  These cut the slow tail (p95 1074 → 869 ms, worst 1709 → 908 ms). The median didn't change measurably:
  Gemini's own speed moves by ±100 ms between runs. Details are in the report.
* Speech recognition heard 17 / 25 robot-voice questions exactly; the rest had small errors such as
  "touchscreen" → "dutch screen". Answers were still sensible.

**Phase 4: 20 interruptions with real Gemini** (`tools/bargein_benchmark.py`, full table in
[reports/phase4_bargein_benchmark.md](reports/phase4_bargein_benchmark.md))

| What | median | p95 | min | max |
|---|---|---|---|---|
| **Cancellation time** (interrupting speech confirmed → assistant audio stopped) | **4.8 ms** | 5.6 ms | 1.7 ms | 6.1 ms |
| Same, from the first moment of your speech (+160 ms confirmation) | 164.8 ms | 165.6 ms | 161.7 ms | 166.1 ms |
| Server: Gemini stream + voice task cancelled | 3.2 ms | 4.0 ms | 1.3 ms | 4.5 ms |

* **Cancellation under 150 ms: 20 / 20.** Stale audio after the stop: **0 chunks.** All 20 "Stop. Give me only
  the short answer." follow-ups got a short answer to the interrupted question.
* Measured on one machine (localhost). In the browser, the sound needs one more audio buffer plus the speaker's
  output delay to go silent; the app shows this too. Over Wi-Fi, add the network round trip (a few ms).
* The 160 ms confirmation is deliberate, so coughs and clicks don't interrupt the assistant.
* *First audible sound* is measured in the browser (the **First sound** tile), not by the robot client.

---

## Tests

```bash
# macOS/Linux                                   # Windows: use .venv\Scripts\python instead
.venv/bin/python -m pytest -q                   # 57 automatic tests (Phases 1–4), ~32 s, no paid API calls
.venv/bin/python tools/vision_benchmark.py      # Phase 2 benchmark → reports/phase2_vision_benchmark.md
.venv/bin/python tools/turn_benchmark.py        # Phase 3: 25 spoken questions → reports/phase3_benchmark.md
                                                #   (needs the app running and GEMINI_API_KEY; uses ~50 Gemini calls)
.venv/bin/python tools/bargein_benchmark.py     # Phase 4: 20 interruptions → reports/phase4_bargein_benchmark.md
.venv/bin/python -m backend.evaluation.benchmark   # summary of your own questions in the browser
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
7. Click **Show the text context sent to the AI** to see exactly what the answer model reads.
8. **Ask "What am I holding?"** You see live captions, then the answer types out and is spoken. The **TTFAB** and
   **First sound** tiles show the timing, and a ▶ button replays the answer.
9. **Ask "What is its purpose?"** The answer knows what "its" means.
10. **Swap the object and ask "What do you see now?"** The answer shows "Changed since your last question: …".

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
  intelligence/             asr.py (speech-to-text), llm.py (Gemini answers), tts.py (voice),
                            context_manager.py (conversation memory + what the model is told)
  streaming/pipeline.py     turn pipeline: ASR → LLM → TTS, early start, barge-in, timings
  streaming/outbox.py       outgoing queue with an urgent lane (barge-in) and stale-audio purge
  evaluation/               latency.py (timing stats), synthetic_video.py, benchmark.py (TTFAB statistics)
  downloads.py              downloads the models on first run (~150 MB, into models/)
tools/                      test client, test-audio maker, vision / turn (TTFAB) / barge-in benchmarks
tests/                      test_phase1.py (14), test_phase2.py (15), test_phase3.py (19), test_phase4.py (9)
reports/                    benchmark results
```

---

## Settings and API keys

* All settings live in **`.env`** (copy it from `.env.example`). The comments in that file explain every setting.
* The **API key stays on the server only**. It is never sent to the browser, and `.gitignore` keeps `.env` out of Git.
* AI: **Gemini** describes the camera and writes the answers (one key for both). Claude can describe the camera
  instead (`VLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY`).
* Speech-to-text and the voice run **locally** (free, no key, models downloaded on first run).
* **Setup:** the assignment allows a "Docker-based **or** scripted setup". We use the scripted setup (`run.py`),
  which works on all three systems.

---

## Known limitations (so far)

* **TTFAB < 500 ms is not reached with Gemini** (median ~0.6–1.1 s depending on Gemini's load): Gemini's time
  to its first word is most of it.
  From its first word to our first audio byte takes another ~100–270 ms (waiting for a speakable piece + voice).
* **Use headphones** for the demo. Loud speakers can leak the assistant's voice back into the mic. The echo guard
  catches most of it, but not all.
* Speech recognition still makes some mistakes with strong noise or unusual names (~6–8 % of words in our accent tests).
* **Gemini has no internet access here**, so questions about today's news or live sports scores can't be answered
  with current facts.
* **Barge-in with laptop speakers:** if the microphone hears the assistant's own voice, it can interrupt itself.
  Chrome's echo cancellation removes most of it, but **use headphones** for the demo. `BARGE_IN=0` turns it off.
* The frame-filter thresholds were tuned on synthetic video. In a very dark room, if you see extra keyframes, raise
  `VISION_CHANGE_PIXEL_FRAC` in `.env`; if small objects are missed, lower it.
* A very small object (like a coin) may not trigger a keyframe on its own. It is still caught by the more
  sensitive re-check when you start speaking.
* Object names come from the AI, and synonyms ("phone" / "smartphone") are not merged yet.
* Tested on macOS (Python 3.14). Windows and Linux use the same Python code, but haven't been tried on a real
  machine yet.
