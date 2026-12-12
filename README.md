# Real-Time Multimodal Voice Agent

Browser-based assistant that sees (webcam), listens (microphone), and — in later
phases — answers with streaming speech and supports barge-in. Built for the
Wipro Top Coder Challenge (sub-500 ms video-to-speech streaming).

| Phase | Scope | Status |
|---|---|---|
| 1 | Streaming ingestion (audio + video over WebSocket), Silero VAD, speech start/end | **done** |
| 2 | Dynamic frame sampling, scene-change detection, visual buffer, vision model | **done** |
| 3 | Streaming ASR → multimodal LLM → streaming TTS, TTFAB measurement | planned |
| 4 | Barge-in: cancel playback / LLM / TTS in < 150 ms | planned |

---

## Phase 1 – Streaming Ingestion & VAD

### What it does

```
Browser                                         Backend (FastAPI + asyncio, one Session per socket)
───────                                         ─────────────────────────────────────────────────
getUserMedia ─┬─ mic ─ AudioWorklet ─ 16 kHz int16, 512-sample (32 ms) chunks ─┐
              │                                                                 │  one WebSocket
              └─ cam ─ <video> ─ canvas ─ JPEG @ 5 fps (skipped under backpressure) ┤  binary frames:
                                                                                │  [kind|seq|ts|payload]
                                                                                ▼
                                    receive loop ── demux ──┬─► AudioStream queue (bounded, 2 s)
                                                            │       └─► re-chunk ─► Silero VAD (ONNX)
                                                            │               └─► VADSegmenter ─► speech_start / speech_end
                                                            └─► VideoStream queue (bounded, 2 frames, latest wins)
                                                                    └─► OpenCV JPEG decode (thread pool)
                                    sender task ◄── bounded outbox ◄── events, 10 Hz VAD level, 1 Hz stats
```

* **One WebSocket, two kinds of frames.** Binary frames carry media with a 13-byte header
  (`kind u8 | seq u32 | client_ts f64`, see [backend/streaming/protocol.py](backend/streaming/protocol.py)).
  Text frames carry JSON control messages and events.
* **Audio is never buffered on the client.** The AudioWorklet emits each 32 ms chunk as soon as it is full.
  The browser resamples to 16 kHz if it can; otherwise (Firefox) the worklet downsamples.
* **Video never delays audio.** A frame is skipped when the socket has more than 256 KB unsent or a JPEG
  encode is still in progress. On the server, the video queue keeps only the newest frames.
* **Bounded everything.** Audio queue (2 s), video queue (2 frames), and outbound queue (256 msgs) all have caps.
  When one overflows, the oldest item is dropped and counted, so latency can never grow without limit.
  Meter messages are shed before events.
* **VAD.** This uses Silero VAD v5 through ONNX Runtime, without PyTorch. The model is shared across
  connections, and each connection keeps its own recurrent state. A hysteresis state machine
  ([backend/ingestion/vad.py](backend/ingestion/vad.py)) needs 160 ms of speech to confirm a start and
  400 ms of silence to confirm an end. Each segment keeps 300 ms of pre-roll so the first syllable is not lost.
  The full segment audio is kept for ASR in Phase 3.
* **VAD runs inline on the event loop.** It costs about 0.09 ms per 32 ms chunk, which is less than the
  ~0.13 ms of handing it to a thread pool. A backlog is processed in batches of at most 16 chunks,
  with a yield between batches.
* **Timing is built in.** Every event carries the client capture timestamp of the chunk that triggered it.
  The browser computes `now - trigger_client_ts` on its own clock, so the event latency is not affected
  by clock skew between machines.

### Files

| File | Purpose |
|---|---|
| [start.command](start.command), [run.py](run.py) | One-click launcher: start server, open Chrome, auto-stop when the tab closes |
| [backend/main.py](backend/main.py) | FastAPI app: `/ws`, `/presence`, `/health`, serves `frontend/` |
| [backend/config.py](backend/config.py) | All settings (env vars / `.env`) |
| [backend/streaming/protocol.py](backend/streaming/protocol.py) | Binary media frame format |
| [backend/streaming/websocket_manager.py](backend/streaming/websocket_manager.py) | Per-connection `Session`: tasks, demux, outbound queue, stats |
| [backend/ingestion/audio_stream.py](backend/ingestion/audio_stream.py) | Re-chunking, bounded audio queue, VAD loop, speech segments |
| [backend/ingestion/vad.py](backend/ingestion/vad.py) | Silero ONNX wrapper + VAD state machine |
| [backend/ingestion/video_stream.py](backend/ingestion/video_stream.py) | Bounded latest-frame queue, OpenCV decode |
| [backend/evaluation/latency.py](backend/evaluation/latency.py) | Rolling timing statistics (mean/p50/p95/min/max) |
| [frontend/index.html](frontend/index.html), [style.css](frontend/style.css), [app.js](frontend/app.js) | UI, capture, WebSocket client |
| [frontend/audio-processor.js](frontend/audio-processor.js) | AudioWorklet: mic → 16 kHz int16 chunks |
| [tools/make_test_audio.py](tools/make_test_audio.py) | Builds the speech fixture (2 utterances) with `say`/`espeak-ng` |
| [tools/ws_test_client.py](tools/ws_test_client.py) | Headless client: streams a WAV + synthetic frames, prints events and stats |
| [tests/test_phase1.py](tests/test_phase1.py) | Protocol, state machine, Silero, full WebSocket path |

### Setup

Requires Python 3.11+ (developed on 3.14, macOS arm64).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # optional
```

The Silero model (~2 MB) downloads to `models/silero_vad.onnx` on first start.

### Run

**Easiest:** double-click `start.command` in Finder, or run `./start.command` in a terminal.
The first run creates `.venv` and installs the dependencies. After that:

* the server starts and Chrome opens the app;
* closing the tab stops the server about 5 s later (a reload does not stop it, and neither does an active voice session).

Equivalent commands:

```bash
python run.py                            # start + open browser + auto-stop when the tab closes
python run.py --keep-alive               # don't auto-stop
python -m backend.main                   # plain server only, http://127.0.0.1:8000
SAVE_SEGMENTS=1 python run.py            # also write each utterance to recordings/*.wav
```

A browser page cannot start a local program, which is why a launcher is needed. The Python server must run
because it hosts the VAD model and, from Phase 3, keeps the API keys out of the browser.
`localhost`/`127.0.0.1` count as a secure context, so camera and mic work without HTTPS.

**UI:** chat-style layout.

* **Left sidebar:** chat history and a *New chat* button. Chats are stored in the browser's localStorage.
* **Centre:** each utterance appears as a voice-message bubble with its waveform and a ▶ button that plays exactly
  the audio the server received.
* **Bottom:** a **Start** button turns the camera and mic on; it changes to **Stop** while recording. Nothing is captured until you press Start, and every launch with `start.command` opens a fresh chat.
* **Right panel:** live camera with stats. Toggle it with the icon at the top right.

### Test

```bash
pytest -q                                              # 14 tests, ~2 s
python tools/ws_test_client.py tests/fixtures/speech_sample.wav --expect 2   # needs the server running
python tools/make_test_audio.py                        # regenerate the fixture (optional)
```

### What you should see

Browser:
1. The camera pill turns green and the preview is live. *Frames captured / sent / decoded on server* count up at about 5 per second.
2. The microphone pill shows `live · 16000 Hz → 16 kHz` (or `48000 Hz → 16 kHz` on Firefox).
3. The WebSocket pill shows `connected`. The pipeline pill shows `listening`, and the RTT tile shows a few ms.
4. While you speak, the VAD meter rises above the yellow threshold line and the dot turns pink.
   About 160 ms after you start, a "You – speaking…" entry appears.
5. About 400 ms after you stop, the entry finalises with the segment duration and timings.
   *End-of-speech delay* shows ~384 ms (the silence hangover). *VAD event latency* shows the pipeline cost on top of that.
6. Click **Stop**, then **Start** again. The session restarts cleanly. If you kill the server while running,
   the client reconnects with exponential backoff once the server is back.

Headless client (actual output on an M-series MacBook, localhost, real-time pacing):

```
  vad.speech_start  boundary=   1024ms delay= 160ms server_lag=0.61ms event_latency=1.9ms
  vad.speech_end    boundary=   3424ms delay= 384ms server_lag=1.09ms event_latency=2.6ms duration=2400ms
  vad.speech_start  boundary=   4800ms delay= 160ms server_lag=0.45ms event_latency=1.4ms
  vad.speech_end    boundary=   7008ms delay= 384ms server_lag=1.21ms event_latency=2.9ms duration=2208ms
Detected 2 speech segment(s), 46 video frames sent.
VAD event latency (chunk sent -> event received): mean 2.2 ms, max 2.9 ms
```

The server stats JSON printed after these lines reported the following:

* Audio: 286 chunks in, 286 processed, 0 dropped.
* Video: 46 frames received, 46 decoded, 0 dropped.
* `vad_infer_ms`: p50 0.80, p95 1.12.
* `frame_decode_ms`: p50 1.19, p95 1.83.

### Phase 1 measurements and what they mean

| Metric | Measured | Notes |
|---|---|---|
| Silero inference per 32 ms chunk | 0.09 ms (tight loop), 0.8 ms p50 when paced in real time | Paced runs are slower because the CPU idles between chunks and caches go cold. Either way it is < 4 % of the chunk duration. |
| Server lag (packet arrival → event sent) | 0.4–1.2 ms | |
| Event latency (chunk sent → event received, localhost) | 1.4–2.9 ms | Excludes the network. Over Wi-Fi, add RTT/2. |
| Speech-start confirmation | 160 ms | `VAD_MIN_SPEECH_MS`. A deliberate trade-off that filters clicks and coughs. |
| End-of-speech confirmation | 384 ms | `VAD_MIN_SILENCE_MS` (400 ms rounded to 12 frames). |

**Important for Phase 3.** The end-of-speech hangover is the largest fixed delay in the pipeline. Two ways to count TTFAB:

* **From the confirmed end of speech.** The hangover is not counted, which is the usual industry convention.
* **From the true end of speech** (`boundary_ms`). The hangover is counted.

Both timestamps are recorded so both numbers can be reported. Lowering `VAD_MIN_SILENCE_MS` to 250–300 ms
reduces the delay, but people pausing mid-sentence will get cut off more often.

### Known limitations (Phase 1)

* The mic uses browser `echoCancellation`, which Phase 4 relies on to avoid self-interruption. Speakers that
  are too loud can still leak the assistant's voice into the mic. Headphones are recommended for the demo.
* The Firefox fallback downsamples with a box filter, which is a weaker anti-alias filter than Chrome's resampler.
  This is fine for VAD and ASR, but Chrome/Edge are the primary targets.
* The Docker setup will be added with the final deliverables.

---

## Phase 2 – Dynamic Visual Buffering & Token Optimization

### What it does

```
browser camera ──(fps set by server: 8 changing / 4 normal / 2 idle)──► JPEG over WebSocket
                                                                            │
server: decode (OpenCV) ─► FrameAnalyzer ─► KeyframeSelector ──skip──► counted by reason
          ~1.9 ms           ~0.3–1.3 ms       │                         (redundant, motion,
                                              │                          settling, dark, reverted)
                                              └─keyframe─► VisualMemory ─► vision model (1 call in flight,
                                                            (6 keyframes,     newest wins, ≥1 s apart)
                                                             objects seen,        │
                                                             change log)  ◄───────┘ scene description (JSON)
                                                                 │
                                                                 └─► context_text(): ~300–900 chars for the LLM (Phase 3)
```

1. **Frame resizing and comparison.** Each frame is shrunk to 160 px and blurred to remove noise. It is then compared with
   the **last keyframe**, not just the previous frame, so a slow drift still adds up to a change. Two measures are used:
   * the *fraction of changed pixels*, with brightness normalised so auto-exposure doesn't count;
   * the *H-S colour histogram distance* (Bhattacharyya), which ignores brightness, so lighting flicker doesn't count.
2. **Scene-change detection.** When either measure passes its threshold, the selector waits until frame-to-frame
   motion stays low for 400 ms. It then keeps the **sharpest settled frame** (Laplacian variance), so the model never
   sees a blurry hand in mid-motion.
   * If the view returns to the old keyframe (a hand just passed through), nothing is sent.
   * If motion never stops, the sharpest frame is taken after 2 s.
3. **Redundant-frame filtering.** Frames that look like the current keyframe are skipped, and so are dark or covered-lens
   frames and frames in mid-motion. Every skip is counted by reason.
4. **Dynamic sampling.** The server sends `video.config` messages and the browser changes its capture rate:
   8 fps while the scene changes, 4 fps normally, 2 fps after 4 s of no change.
5. **Fresh context when you speak.** When the VAD hears you start talking, the newest frame is re-checked with
   lower thresholds. A small change produces a new keyframe; otherwise the current one is marked "verified". The
   description is then up to date by the time you finish your question (demo scenario 2).
6. **Visual context extraction.** Keyframes go to a vision-language model: **Google Gemini** (`google-genai` SDK,
   default `gemini-3.5-flash-lite`), or Claude (`anthropic` SDK) as an alternative. It uses structured output
   (a JSON schema with `summary`, `objects`, `main_object`, `activity`, `visible_text`) and minimal thinking for
   speed. The previous objects are passed along so names stay
   consistent.
7. **Compact visual memory and context optimization.** The memory holds the current scene, an object registry with
   first and last seen times (for "the object I showed earlier"), and a change log ("appeared: laptop · disappeared:
   water bottle"). `context_text()` turns it into a few hundred characters of text, whose size stays bounded however
   long the session runs.

The **"What the assistant sees"** card in the right panel shows the live description, the object chips, recent
keyframes (yellow border = being described, green = described) and **Show the text context sent to the AI**.
In the chat, a small scene card appears each time the view changes.

### Enabling scene descriptions (optional)

Everything above except the descriptions works **without an API key**. To turn the descriptions on:

```bash
cp .env.example .env        # if you have not already
# edit .env and set:
#   VLM_PROVIDER=gemini
#   GEMINI_API_KEY=<your key from Google AI Studio>
./start.command
```

The model is `GEMINI_MODEL` (default `gemini-3.5-flash-lite`, measured at about 1–2.4 s per keyframe and correct
on the test frames). To use Claude instead, set `VLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`. Each keyframe
costs one vision request: one 512 px image plus a short JSON reply. Keyframes only happen when the scene changes, and are capped by
`VLM_MIN_INTERVAL_S`. The key stays on the server and is never sent to the browser.

### Files

| File | Purpose |
|---|---|
| [backend/vision/frame_processor.py](backend/vision/frame_processor.py) | `FrameAnalyzer` (resize, blur, histogram, sharpness) and the `KeyframeSelector` state machine |
| [backend/vision/visual_buffer.py](backend/vision/visual_buffer.py) | `VisualMemory`: keyframes, object registry, change log, `context_text()` |
| [backend/vision/describer.py](backend/vision/describer.py) | Vision-language model clients (Gemini, Claude; structured JSON output) |
| [backend/vision/vision_pipeline.py](backend/vision/vision_pipeline.py) | Per-session orchestration, fps hints, one-in-flight model worker, metrics |
| [backend/evaluation/synthetic_video.py](backend/evaluation/synthetic_video.py) | Synthetic webcam footage with ground truth (noise, jitter, flicker, hand, swaps, covered lens) |
| [tools/vision_benchmark.py](tools/vision_benchmark.py) | Benchmark: writes [reports/phase2_vision_benchmark.md](reports/phase2_vision_benchmark.md) |
| [tests/test_phase2.py](tests/test_phase2.py) | 15 tests: analysis, selection, refresh, fps, memory, model worker, WebSocket path |

### Test

```bash
pytest -q                                   # 29 tests (Phase 1 + 2), ~20 s
python tools/vision_benchmark.py            # filter benchmark, writes reports/phase2_vision_benchmark.md
python tools/vision_benchmark.py --vlm-images photos/   # + model accuracy on your photos (needs API key)
```

For `--vlm-images`, take a few photos with your phone and name them `<label>_<n>.jpg`, for example
`laptop_1.jpg`, `phone_1.jpg` or `water-bottle_1.jpg`. A photo counts as correct when the model lists that label.

**In the browser** (`./start.command`, then press **Start**):

1. Hold still. *Vision pipeline → Capture rate* drops to **2 fps** after about 4 s, and the filter bar climbs above 90 %.
2. Show a water bottle and hold it still. Within about half a second a new keyframe appears in the strip.
   With an API key, the description and object chips update and a scene card appears in the chat.
3. Wave your hand across the camera and take it away. The keyframe count does **not** go up (`reverted`).
4. Cover the lens. Frames are counted as *dark* and no keyframe is made.
5. Swap the bottle for a laptop. You get one new keyframe, and the chat card says
   "appeared: laptop · disappeared: water bottle".
6. Click **Show the text context sent to the AI**. The text lists the current view and, under *SEEN EARLIER*, the water bottle.

### Results (measured, synthetic footage, 10 seeds; full table in [reports/phase2_vision_benchmark.md](reports/phase2_vision_benchmark.md))

| Metric | Fixed 8 fps | Dynamic sampling |
|---|---|---|
| Frames sent by the browser | 1920 | **1074 (56 %)** |
| Frames filtered (not sent to the model) | **97.9 %** | 96.3 % |
| Real scene changes caught (recall) | **40 / 40 (100 %)** | 40 / 40 (100 %) |
| False keyframes / keyframes from flicker, passing hand, covered lens | **0 / 0** | 0 / 0 |
| Keyframes not taken mid-motion | 40 / 40 | 40 / 40 |
| Change → keyframe delay, mean / p95 | 0.49 s / 0.62 s | 0.55 s / 0.62 s |
| Analysis per frame p50 / p95 | 0.33 / 0.38 ms | 0.34 / 0.38 ms |
| Est. image tokens: every frame vs keyframes only | 787 k → 10 k (−98.7 %) | 440 k → 10 k (−97.6 %) |

A live run through the real server, streaming the same footage in real time over the WebSocket, measured
decode p50 1.9 ms, analysis p50 1.3 ms and **arrival → decision p50 3.4 ms** (p95 4.5 ms). It also caught 4 keyframes
for 4 changes and filtered 96 % of frames.

**Not yet measured:** the vision model's accuracy and latency on real images. That needs an API key and runs with
`--vlm-images`. The token comparison is against sending every frame. A smarter baseline (one image per question)
would show smaller savings. Phase 3 reports the real per-turn token use.

### Known limitations (Phase 2)

* The thresholds were tuned on synthetic footage. In a very dim room, real webcam noise can be higher. If you see
  extra keyframes, raise `VISION_CHANGE_PIXEL_FRAC`; if small objects are missed, lower it.
* A very small object appearing (for example a coin) may stay below the normal threshold. It is still caught
  by the lower speech-start refresh threshold when you ask about it.
* Object names come from the model. They are normalised (lower case, de-duplicated), but synonyms such as
  "phone" and "smartphone" are not merged yet.
