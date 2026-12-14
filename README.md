# Real-Time Multimodal Voice Agent

A voice assistant that runs in the browser. It **listens** through the microphone, **sees** through the webcam,
and **answers out loud**. You can interrupt it at any time by speaking.

Built for the Wipro Top Coder Challenge: *Real-Time Multimodal Voice Agent (Sub-500 ms Video-to-Speech Streaming)*.

* How to run it: [HOW_TO_RUN.md](HOW_TO_RUN.md)
* Full explanation of the work, phase by phase: [WORKDONE.md](WORKDONE.md)
* Architecture diagrams: [reports/architecture.md](reports/architecture.md)
* All measurements: [reports/benchmark_report.md](reports/benchmark_report.md)

---

## Status

| Phase | What it does | Status | Key result |
|---|---|---|---|
| 1 | Stream microphone and camera to the server, detect speech | Done | 0 audio chunks lost, speech events in 1–5 ms |
| 2 | Send only important camera frames to the AI, keep a visual memory | Done | 95–98 % of frames filtered, every real scene change caught |
| 3 | Speech to text, AI answer, spoken reply, all streamed | Done, target not met | First audio after about 0.67 s in tests, 1.16 s in Chrome (target 0.5 s) |
| 4 | Interrupt the assistant while it speaks | Done | Audio stops in about 5 ms (target 150 ms) |

The 0.5 s target in Phase 3 is missed because the cloud AI (Gemini) alone needs about 0.5 s to send its first word.
All other steps together take about 0.15 s.

---

## Quick start

```
git clone https://github.com/Paandubanoth/real-time-voice-agent.git
cd real-time-voice-agent
cp .env.example .env          # then put your Gemini key in .env
python3 run.py                # Windows: python run.py
```

The first start installs everything and downloads about 800 MB of speech models. Chrome then opens the app.
Press **Start** and talk. Details are in [HOW_TO_RUN.md](HOW_TO_RUN.md).

---

## How it works

```
 BROWSER                                SERVER (Python, on your computer)              CLOUD
 -------                                ---------------------------------              -----
 Microphone --audio every 32 ms--+
                                 +-- WebSocket --+--> Speech detection (Silero VAD)
 Webcam ----images 2-8 per sec---+               |              |
                                                 |              v
                                                 |     Speech-to-text (local)
                                                 |              |
                                                 +--> Camera filter (OpenCV)
                                                          |     |
                                                    keyframes only -----------------> Gemini: describe image
                                                          |     |                                |
                                                    Visual memory <-------------------------------+
                                                          |     |
                                                          v     v
                                             question + visual memory + chat history --> Gemini: write answer
                                                                                                 |
                                             Text-to-speech (local Piper) <---- answer text, piece by piece
                                                          |
 Speaker <----- audio in 200 ms pieces -------------------+
```

1. The browser streams microphone audio and camera images to the server over one WebSocket.
2. The server detects when you start and stop speaking.
3. Camera images are filtered. Only frames where the scene really changed are described by Gemini, and the
   description is kept as a short text memory.
4. Your speech is turned into text on your computer. Gemini gets your question, the visual memory and the recent
   conversation, and streams back an answer.
5. Each sentence of the answer is turned into speech as soon as it arrives, and played while the rest is still
   being written.
6. If you speak while the assistant is talking, it stops immediately and listens.

---

## Results

All numbers are measured. Full tables are in [reports/benchmark_report.md](reports/benchmark_report.md).

| Measurement | Result |
|---|---|
| Audio chunks lost (Phase 1 test) | 0 of 286 |
| Camera frames filtered (real webcam) | 94.8 % |
| Real scene changes caught (test video, 10 runs) | 40 of 40 |
| Image tokens saved | about 97 % |
| Time to first answer audio, test program (25 questions, median) | 668 ms (best 406 ms, worst 908 ms) |
| Answers under 500 ms (test program) | 5 of 25 |
| Time to first answer audio, real use in Chrome (35 answers, median) | 1160 ms (heard after 1439 ms) |
| Interruption: time until the audio stops (20 tests, median) | 4.8 ms |
| Interruptions under 150 ms | 20 of 20 (Chrome: 3–7 ms) |
| Speech recognition errors on Indian-English test questions | 15.3 % with the old model, about 6 % now |

---

## Technology

| Part | Tool | Why |
|---|---|---|
| Web page | HTML, CSS, JavaScript | Access to camera, microphone and audio playback in the browser |
| Server | Python, FastAPI, asyncio | Required by the assignment; handles many streams at the same time |
| Connection | WebSocket | One open connection for audio, video and replies in both directions |
| Speech detection | Silero VAD (ONNX Runtime) | Small and accurate; about 1 ms per audio chunk |
| Image processing | OpenCV | Fast image comparison to skip unimportant frames |
| Speech to text | sherpa-onnx: Zipformer (live captions) + Parakeet (final text) | Runs locally, free, fast, good with accents |
| AI (images and answers) | Google Gemini `gemini-3.5-flash-lite` | Fastest Gemini model in our tests, supports images and streaming |
| Text to speech | Piper (voice `en_US-lessac-medium`) | Runs locally, free, about 40–100 ms per sentence |

---

## Project folders

```
run.py, start.command, start.bat     start the app (all systems)
.env.example                         settings template (copy to .env)
frontend/                            the web page (index.html, style.css, app.js, audio-processor.js)
backend/
  main.py, config.py                 server start and settings
  streaming/                         WebSocket session, message format, answer pipeline, send queue
  ingestion/                         audio, video and speech detection (Phase 1)
  vision/                            camera filter, Gemini descriptions, visual memory (Phase 2)
  intelligence/                      speech-to-text, Gemini answers, voice, chat memory (Phase 3)
  evaluation/                        timing and benchmark helpers
tests/                               60 automatic tests
tools/                               benchmark scripts
reports/                             benchmark results and architecture diagrams
```

---

## Known limitations

* The answer starts after about 0.6–1.1 s, not under 0.5 s. The cloud AI is the slow step, and its speed changes
  during the day.
* The free Gemini key has a request limit. If it is reached, the app says so; wait a minute and ask again.
* With laptop speakers, the microphone can hear the assistant and it may interrupt itself. Use headphones.
* Gemini has no internet access here, so it cannot answer questions about today's news or scores.
* Tested on macOS. Windows and Linux use the same code but have not been tried on a real machine.
