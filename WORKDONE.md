# Work Done So Far: Explained Simply

This document explains **everything we have built so far** (all four phases), in the order we built it,
in plain language. Read it from top to bottom. By the end you should be able to explain the whole project to
someone else.

**Contents**

1. [What is this project?](#1-what-is-this-project)
2. [The big picture](#2-the-big-picture-browser--server)
3. [How we started](#3-how-we-started)
4. [Phase 1: Streaming ingestion and voice detection](#4-phase-1--streaming-ingestion--voice-detection-vad)
5. [Making it easy to run](#5-making-it-easy-to-run)
6. [Phase 2: Smart video filtering and visual memory](#6-phase-2--smart-video-filtering--visual-memory)
7. [Switching the AI to Gemini](#7-switching-the-ai-to-gemini)
8. [One command for every computer](#8-one-command-for-every-computer)
9. [Phase 3: The assistant talks back](#9-phase-3-the-assistant-talks-back)
10. [Phase 4: Interrupting the assistant (barge-in)](#10-phase-4-interrupting-the-assistant-barge-in)
11. [The complete flow, start to finish](#11-the-complete-flow-start-to-finish)
12. [Problems we hit and how we fixed them](#12-problems-we-hit-and-how-we-fixed-them)
13. [Numbers we measured](#13-numbers-we-measured-all-real-none-made-up)
14. [What comes next](#14-what-comes-next)
15. [Glossary](#15-glossary-words-you-should-know)
16. [Explaining it in 1 minute](#16-how-to-explain-this-project-in-1-minute)

---

## 1. What is this project?

**Goal:** build a voice assistant that can **see** through your webcam and **talk** back to you, and that is
**fast**. It should start speaking its answer in **less than 0.5 seconds** after you stop talking.

Example of the final product:

> You hold up your phone and ask: *"What am I holding?"*
> Within half a second the assistant starts saying: *"You're holding a smartphone."*
> If you interrupt it while it is talking, it stops immediately and listens.

The assignment (Wipro Top Coder Challenge) splits the work into **4 phases**:

| Phase | What it does | In simple words | Status |
|---|---|---|---|
| 1 | Streaming ingestion and VAD | Get the mic and camera data to the server and detect when you speak | ✅ Done |
| 2 | Dynamic visual buffering and token optimization | Only send *important* camera frames to the AI and remember what it saw | ✅ Done |
| 3 | Streaming AI answer and speech (TTFAB < 500 ms) | Turn your speech into text, ask the AI, and speak the reply fast | ✅ Built · ⚠️ speed target not met (Gemini is slow) |
| 4 | Barge-in (< 150 ms) | Let you interrupt the assistant while it talks | ✅ Done (~5 ms) |

The rule we follow: **finish and test one phase before starting the next.**

---

## 2. The big picture: browser ↔ server

The project has **two halves** that talk to each other:

```
 ┌──────────────── BROWSER (frontend) ────────────────┐          ┌──────────── PYTHON SERVER (backend) ────────────┐
 │  index.html  – the page layout                      │          │  FastAPI app (backend/main.py)                  │
 │  style.css   – how it looks (dark theme)            │  ◄────►  │  • receives audio + video                       │
 │  app.js      – captures mic & camera, sends data,   │ WebSocket│  • detects speech (Silero VAD)                  │
 │                shows results                        │          │  • filters video frames (OpenCV)                │
 │  audio-processor.js – converts mic sound to numbers │          │  • asks the AI what it sees (Gemini)            │
 └─────────────────────────────────────────────────────┘          └─────────────────────────────────────────────────┘
```

**Why do we need a server at all? Why not do everything in the browser?**

1. **API keys must be secret.** If the Gemini key were inside `app.js`, anyone could open the browser's developer
   tools and steal it. The server keeps it hidden.
2. **The AI models and tools are Python.** Silero VAD (speech detection) and OpenCV (image processing) run in Python.
3. **The assignment asks for it:** FastAPI, WebSockets, asyncio.

**What is a WebSocket?**
A normal web request is like sending a letter: you ask, you get one answer, and the connection closes. A
**WebSocket** is like a **phone call**: the connection stays open, and both sides can send data at any moment. We
need this because audio and video flow **continuously**, many times per second.

---

## 3. How we started

1. **We read the assignment** and listed the four phases and the rules: no fake numbers, no placeholder code
   claimed as complete, keep API keys in environment variables, and give run and test commands.
2. **We chose the tools** (the assignment suggested most of them):

   | Need | Tool we chose | Why |
   |---|---|---|
   | Web server | **FastAPI** + **uvicorn** | Modern, fast, supports WebSockets and `async` |
   | Doing many things at once | **asyncio** | Lets the server handle audio, video and AI calls at the same time without waiting |
   | Detecting speech | **Silero VAD** (ONNX version) | Accurate, small (2 MB), runs in about 1 ms. ONNX means we don't need the big PyTorch library |
   | Image processing | **OpenCV** | The standard library for comparing and resizing images |
   | Numbers and arrays | **NumPy** | Audio and images are just big arrays of numbers |
   | Vision AI | **Gemini** (Google) | Fast, cheap, understands images |
   | Testing | **pytest** | Automatic tests |

3. **We designed the folder structure** so each part has its own file:

   ```
   real-time-voice-agent/
   ├── run.py                  ← start everything with one command
   ├── start.command / start.bat   ← shortcuts for Mac / Windows
   ├── requirements.txt        ← list of Python libraries
   ├── .env.example            ← template for settings and API keys
   ├── frontend/               ← what runs in the browser
   │   ├── index.html, style.css, app.js, audio-processor.js
   ├── backend/                ← what runs on the server
   │   ├── main.py             ← the web server and its endpoints
   │   ├── config.py           ← all settings in one place
   │   ├── streaming/          ← WebSocket handling and the message format
   │   ├── ingestion/          ← audio, video and speech detection (Phase 1)
   │   ├── vision/             ← frame filtering, memory and the AI describer (Phase 2)
   │   ├── intelligence/       ← speech-to-text, Gemini answers, voice, conversation memory (Phase 3)
   │   └── evaluation/         ← timing and measurement tools
   ├── models/                 ← AI model files, downloaded automatically on first run (not in Git)
   ├── tests/                  ← automatic tests for Phases 1–4 (57 tests)
   ├── tools/                  ← test clients and the benchmark script
   └── reports/                ← benchmark results
   ```

4. **All settings in one place.** `backend/config.py` reads every setting (thresholds, port, API keys) from
   environment variables or the `.env` file. No other file reads secrets directly. This is good engineering:
   one place to change things, and keys never end up in code.

---

## 4. Phase 1: Streaming ingestion and voice detection (VAD)

**Goal of Phase 1:** continuously send microphone audio and webcam video from the browser to the server, and have
the server detect **exactly when you start and stop speaking**.

### 4.1 Capturing the microphone (browser)

```
Microphone → getUserMedia() → AudioWorklet (audio-processor.js) → 16 kHz numbers → chunks of 512 → WebSocket
```

* `getUserMedia()` is the browser function that asks **"Allow microphone?"** and gives us the live sound.
* Sound from a mic arrives as numbers, usually **48,000 numbers per second** (48 kHz).
* Speech AI only needs **16,000 per second** (16 kHz). We ask the browser for 16 kHz directly, and Chrome converts
  it with a good built-in filter. If a browser can't (Firefox), our **AudioWorklet** (a small program running in a
  separate audio thread, so it never stutters) **down-samples** it by averaging groups of samples.
* It converts the numbers to **16-bit integers** (`int16`), which takes half the space of floats.
* It groups them into **chunks of 512 samples = 32 milliseconds** of sound. Why 512? Because the Silero VAD model
  requires exactly 512 samples per check at 16 kHz.

### 4.2 Capturing the camera (browser)

* `getUserMedia()` also gives the webcam video.
* Several times per second, `app.js` draws the current video frame onto a hidden **canvas**, compresses it to
  **JPEG** (a compressed image) and sends it.
* **Backpressure:** if the network is slow and more than 256 KB are still waiting to be sent, the browser **skips**
  that frame instead of piling them up. Old frames are useless in a real-time system, so it's better to send
  fresh ones.

### 4.3 The message format (our "protocol")

Audio and video travel through **one** WebSocket. How does the server know which is which?
Every binary message starts with a tiny **13-byte header**:

```
┌──────────┬─────────────┬───────────────────────┬─────────────────────────┐
│ kind (1) │ seq (4)     │ client_ts (8)         │ payload                 │
│ 1=audio  │ counter     │ time it was captured  │ audio samples / JPEG    │
│ 2=video  │ 0,1,2,3…    │ (ms, browser clock)   │                         │
└──────────┴─────────────┴───────────────────────┴─────────────────────────┘
```

* **kind**: is this audio or video?
* **seq** (sequence number): lets the server notice missing or out-of-order packets.
* **client_ts** (timestamp): when the browser captured it. This is how we **measure latency**.

Control messages (like "hello", "ping", "stop") are sent as small **JSON text** messages instead.
Code: `backend/streaming/protocol.py`.

### 4.4 Receiving on the server: queues and tasks

When a browser connects, the server creates a **Session** (`backend/streaming/websocket_manager.py`). Each
session runs several **independent async tasks** at the same time:

```
                         ┌──► audio queue (max 64 chunks ≈ 2 s) ──► AUDIO task: VAD
 WebSocket ──► RECEIVER ─┤
                         └──► video queue (max 2 frames)         ──► VIDEO task: decode JPEG → vision
                                                                     SENDER task: sends events back to browser
                                                                     STATS task: sends numbers every second
```

**Why separate tasks and queues?** So that a slow part never blocks a fast part. If decoding video takes a
moment, audio keeps flowing.

**Why "bounded" queues (with a maximum size)?** If something gets stuck, an unlimited queue would grow forever,
use all the memory and add huge delays. With a limit:

* **Audio queue (64 chunks):** if it is full, the oldest audio is dropped and **counted**, so we can see it in the stats.
* **Video queue (2 frames), "latest wins":** if a new frame arrives while two are waiting, the oldest one is thrown
  away. For live video, only the newest frame matters.

### 4.5 Voice Activity Detection (VAD): the heart of Phase 1

For every 32 ms chunk, the **Silero VAD** model answers one question:
**"How likely is it that this chunk contains human speech?"**, giving a number between 0 and 1.

But raw numbers are noisy: a cough might score 0.7, and a short pause between words might score 0.2. So we built
a **state machine** with rules (`backend/ingestion/vad.py`):

```
           probability > 0.5 for 160 ms in a row
  SILENCE ─────────────────────────────────────────►  SPEECH
     ▲                                                  │
     │       probability < 0.35 for 400 ms in a row      │
     └──────────────────────────────────────────────────┘
```

| Rule | Value | Why |
|---|---|---|
| Start threshold | 0.5 | Above this, the chunk counts as speech |
| Stop threshold | 0.35 | Lower than the start threshold. This is called **hysteresis**: it stops the state flipping back and forth when the probability hovers around 0.5 |
| Minimum speech | 160 ms | Ignores clicks, coughs, a door banging |
| Minimum silence | 400 ms | A short pause between words doesn't end your sentence. After 400 ms of silence we decide **you finished talking** (end of turn) |
| Pre-roll | 300 ms | When speech is confirmed, we also keep the 300 ms **before** it, so the first syllable isn't cut off |
| Maximum length | 30 s | Safety limit so memory can't grow forever |

When speech starts or ends, the server sends `vad.speech_start` / `vad.speech_end` events to the browser,
which shows a **voice bubble** in the chat with a waveform and a play button.

> **Why does this matter for later phases?** The moment of `speech_end` is when the timer for the
> **500 ms answer target** starts. The faster and more reliably we detect it, the faster the assistant can reply.

### 4.6 Measuring latency honestly

Measuring time across two computers is tricky because their clocks are never perfectly in sync. Our trick:

1. The browser stamps each chunk with **its own clock** (`client_ts`).
2. The server sends that **same timestamp back** in the event it triggers.
3. The browser computes `now − client_ts` using **its own clock again**.

Both times come from the same clock, so the result is exact. This is called **clock-skew-free** measurement.

### 4.7 The chat-style interface

* **Left sidebar:** chat history, **New chat** button and server status (like ChatGPT).
* **Middle:** the conversation: voice bubbles, scene cards, and the **Start / Stop** button at the bottom.
* **Right panel:** live camera, latency tiles and detailed stats.
* Chats are saved in the browser's **localStorage**, so they belong only to that browser on that computer.
* **Nothing is recorded until you press Start.** Every launch opens a **fresh chat**.

### 4.8 Phase 1 testing

* **14 automatic tests** (`tests/test_phase1.py`): the message format, the VAD state machine, the real Silero
  model, and a full WebSocket round trip.
* A **headless test client** (`tools/ws_test_client.py`) streams a real speech recording to the server, like a
  robot user.
* **Manual test in Chrome:** you confirmed it works.

---

## 5. Making it easy to run

You asked: *"Why do I need to start a server and type an address? Can't the page just open?"*

A web page **cannot start programs on your computer** (that would be a security risk), so something must start
the server first. We made that automatic:

* **`run.py`** starts the server, waits until it is ready, then **opens Chrome** at the right address by itself.
* **Auto-shutdown:** the page keeps a small "presence" connection to the server. When you close the last tab, the
  server waits **5 seconds** (so a page reload doesn't kill it) and then **stops by itself**. It never stops while
  a voice session is active.
* `?new=1` in the address tells the page to **start a new chat** on every launch.

---

## 6. Phase 2: Smart video filtering and visual memory

### 6.1 The problem

The camera sends up to **8 frames per second**. If we sent every frame to the vision AI:

* **Too slow:** each AI call takes about 1–2 seconds. We can't make 8 per second.
* **Too expensive:** AIs charge by **tokens**. One 640×480 image ≈ **410 tokens**, so 8 fps × 60 s ≈ **200,000
  tokens per minute**.
* **Pointless:** most frames are almost identical. If you sit still, frame 2 looks just like frame 1.

**Phase 2 idea:** look at every frame **cheaply** on the server, and send a frame to the AI **only when the scene
really changed**. That chosen frame is called a **keyframe**.

### 6.2 Step 1: Analyse each frame cheaply (`backend/vision/frame_processor.py`)

For each frame, OpenCV computes a few quick "fingerprints". This takes about **1–2 ms**.

```
640×480 colour frame
   ↓ shrink to 160 px wide (16× fewer pixels → fast, and tiny noise disappears)
   ↓ convert to grayscale + slight blur (removes camera grain)
   ↓ subtract the average brightness (so auto-exposure changes don't look like a new scene)
   ├─► small gray picture      → compare pixel by pixel with the keyframe
   ├─► colour histogram        → which colours are present and how much
   ├─► sharpness (Laplacian)   → is the frame crisp or motion-blurred?
   └─► brightness              → is the lens covered or the room dark?
```

Comparing a frame with the last keyframe gives two numbers:

* **pixel change**: what fraction of pixels changed a lot. More than **10%** = the *shape or layout* changed.
* **colour change** (Bhattacharyya distance): how different the colour mix is. More than **0.20** = *new things* appeared.

If **either** number is above its limit, the scene has changed.

### 6.3 Step 2: Decide which frames to keep (the keyframe selector)

A second **state machine** decides:

```
 STABLE ──(big change vs keyframe)──► CHANGING
   ▲                                     │
   │   wait until the picture is STILL for 0.4 s,
   │   then keep the SHARPEST still frame as the new keyframe
   └─────────────────────────────────────┘
```

Every frame ends up either **kept** or **skipped, with a reason**:

| Result | When | Example |
|---|---|---|
| ✅ keyframe "initial" | The very first good frame | You press Start |
| ✅ keyframe "scene_change" | The scene changed and then became still | You put a laptop down and keep still |
| ✅ keyframe "timeout" | Things keep moving for 2 s | You keep waving an object. We take the sharpest frame anyway |
| ✅ keyframe "speech_start" | You started talking and something changed slightly | See 6.5 |
| ⏭ skip "redundant" | Same as the keyframe | You sit still |
| ⏭ skip "motion" / "settling" | Still moving, or waiting to settle | Your hand is moving |
| ⏭ skip "reverted" | Something moved and then went **back** to how it was | A hand passes in front and leaves. **No AI call needed** |
| ⏭ skip "dark" | Very dark frame | You covered the lens |

**Why wait for "still"?** A frame taken mid-movement is blurry and half-finished. Waiting 0.4 s for the scene to
settle, then choosing the **sharpest** frame, gives the AI the clearest picture.

### 6.4 Step 3: Dynamic frame rate

The server tells the browser how often to send frames (`video.config` message):

| Situation | Frames per second |
|---|---|
| Scene is changing | **8 fps** (don't miss anything) |
| Recently changed | **4 fps** |
| Nothing changed for 4 s | **2 fps** (save network and CPU) |

You saw this yourself: hold still and the capture rate drops to 2.

### 6.5 Step 4: Fresh view when you start talking

When the VAD detects that you **started speaking**, the server asks the frame filter for a **fresh check** with
**more sensitive** limits (4% instead of 10%). If anything changed even a little, a new keyframe is taken. If
not, the current one is marked **"verified"**.

**Why?** When you ask *"What am I holding?"*, the AI's view must be up to date, and this check happens
**while you are still talking**, so it adds **no waiting time** at the end.

### 6.6 Step 5: Describe the keyframe with AI (`backend/vision/describer.py`)

Only keyframes go to **Gemini** (`gemini-3.5-flash-lite`):

* The image is resized to **512 px wide** (about 262 tokens instead of 410).
* We ask for a **fixed JSON format** (a "schema"), so the answer is always machine-readable:

  ```json
  {
    "summary": "A person holds up a yellow ball with a smiley face.",
    "objects": ["ball", "person", "pillow"],
    "main_object": "ball",
    "activity": "holding up a ball",
    "visible_text": ""
  }
  ```

* We send the **previous object names** too, so the AI keeps calling the same thing by the same name.
* **Protections:**
  * At most **one call per second**.
  * If a new keyframe arrives while the AI is busy, only the **newest** waits ("newest wins"); older ones are skipped.
  * Errors (wrong key, no internet, rate limit) are shown in the panel and **never crash** the app.
  * **Without an API key, everything except the descriptions still works.**

### 6.7 Step 6: Visual memory (`backend/vision/visual_buffer.py`)

The server **remembers** what it has seen:

* **Current view:** the latest description.
* **Object registry:** every object ever seen, with **first seen / last seen** times. Later this lets you ask
  *"what was the thing I showed you earlier?"*
* **Change log:** for example *"appeared: laptop · disappeared: bottle · now holding: phone"*.
* **Last 6 keyframes** (thumbnails shown in the right panel).

From this memory, `context_text()` builds a **short text summary** (a few hundred characters):

```
CURRENT VIEW (2 s ago): A person holds up a yellow ball with a smiley face.
Main object: ball
Visible objects: ball, person, pillow
RECENT CHANGES: 12 s ago appeared: ball · 30 s ago disappeared: phone
SEEN EARLIER: phone (30 s ago), bottle (1 min ago)
```

In **Phase 3**, this text (not images!) is what we give the AI that answers your question. Text is
**tiny and instant** compared with sending images again, and this is the "**token optimization**" in the phase name.
Its size stays small no matter how long you use the app.

### 6.8 Phase 2 in one picture

```
Camera 8/4/2 fps
   ↓
[decode JPEG ~2 ms] → [analyse ~1.4 ms] → [keyframe selector]
                                           │ skip (95% of frames) → counted in stats
                                           ▼ keyframe (5%)
                              [resize 512 px] → [Gemini ~1.5 s] → JSON description
                                                                     ↓
                                                        [visual memory] → context text
                                                                     ↓
                                                  browser: "What the assistant sees" + scene card
```

### 6.9 How we tested Phase 2

**Problem:** to prove the filter works, we need to know the *right answer*: exactly when the scene really
changed. With a real webcam we don't know that precisely.

**Solution: synthetic (computer-generated) video** (`backend/evaluation/synthetic_video.py`). We draw a fake
desk scene, 24 seconds long, with a script of what happens:

```
0–4 s   bottle on desk         ← real change at 0 s
4–5 s   hand swaps it for a laptop
5–8 s   laptop                 ← real change at 5 s
8–10 s  lighting flicker       ← must NOT count
10–11 s hand passes through    ← must NOT count
11–12 s hand brings a phone
12–16 s phone held, shaking    ← real change at 12 s
16–18 s lens covered (dark)    ← must NOT count
18–20 s same phone again       ← must NOT count
20–21 s phone taken away
21–24 s empty desk             ← real change at 21 s
```

We also add **real camera problems**: sensor noise, 1-pixel jitter, auto-exposure drift and motion blur. Then we
check: did the filter catch all **4 real changes** and ignore all the fake ones? We ran it **10 times with
different random noise**.

* `tools/vision_benchmark.py` runs this and writes `reports/phase2_vision_benchmark.md`.
* **15 automatic tests** in `tests/test_phase2.py`.
* A **live test** with the real server, and **your real webcam test in Chrome**.

---

## 7. Switching the AI to Gemini

At first the describer used Anthropic's Claude. You chose to use **Gemini**, so:

1. We added the **google-genai** library.
2. We wrote `GeminiDescriber`. It returns the same JSON format, so nothing else in the code had to change.
   This is the benefit of a **modular** design: the AI provider is replaceable.
3. We **tested several Gemini models** with your key and picked the fastest correct one:

   | Model | Result |
   |---|---|
   | **gemini-3.5-flash-lite** | ✅ correct, about 1 s → **chosen** |
   | gemini-3.5-flash | slow (3–15 s), one timeout |
   | gemini-3.8-flash | rejected our fast "minimal thinking" setting. The code now automatically retries without it |

4. Your key went into **`.env`**, which `.gitignore` keeps out of GitHub, and the browser never sees it.
   We later cleaned up `.env` and `.env.example`: Gemini settings first, Claude as an optional alternative, and a
   simple comment on every line.

After your real webcam test, we fixed 3 small things:

* **Duplicate chat cards** when nothing changed. A card now appears only when something actually changed.
* The top label said "Offline" while the server was connected. It now says "Not started".
* "now holding: person" made no sense. People, faces and hands are no longer treated as "held objects".

---

## 8. One command for every computer

You wanted other people (Windows, Mac, Linux) to run it easily. Now **`run.py` sets everything up by itself**:

```
python run.py
  ├─ Python too old?          → clear message with the download link
  ├─ no .venv folder?         → creates it (a private box of libraries for this project)
  ├─ libraries missing/changed? → installs requirements.txt (it remembers a fingerprint of the file)
  ├─ re-starts itself inside .venv
  ├─ downloads the Silero model if missing
  └─ starts the server → opens the browser
```

`start.command` (Mac/Linux) and `start.bat` (Windows) are just shortcuts for this. Full guide: **HOW_TO_RUN.md**.

The assignment allows a "Docker-based **or** scripted setup", so we chose the scripted setup (`run.py`) and
**no Docker**: it is simpler, and it works on all three systems.

We tested this on a **fresh copy** of the project, the way an evaluator would get it. That test **found a real
bug**: on a fresh Mac Python, downloading the model failed with a certificate (SSL) error. We fixed it by using
the `certifi` certificate bundle.

---

## 9. Phase 3: The assistant talks back

### 9.1 The goal and the problem

**Goal:** you ask a question out loud and the assistant **answers out loud**, starting within **0.5 s** after you
stop talking. The assignment calls this **TTFAB**: Time To First Audio Byte.

An answer needs three AI steps, one after another:

```
your voice ──► (1) speech-to-text ──► (2) AI writes the answer ──► (3) text-to-speech ──► speaker
```

Done naively, each step waits for the previous one to finish **completely**: transcribe all of it, then write
the full answer, then make the whole audio file. That adds up to several seconds. The whole of Phase 3 is about
**not waiting**.

### 9.2 Choosing the tools: we measured first

Before writing code, we **measured** the options with your Gemini key:

| Idea | Measured | Decision |
|---|---|---|
| Send the question as audio to Gemini | ~30 s (!) | ❌ far too slow |
| Send the question as text to Gemini | first word after 0.4–1.2 s | ✅ use Gemini for the answer only |
| Text + camera image to Gemini | ~1.0 s (+450 ms) | only when really needed |
| Local speech-to-text (sherpa-onnx) | ready ~5–100 ms after you stop | ✅ runs on your laptop, free |
| Local voice (Piper) | short sentence in ~40 ms | ✅ runs on your laptop, free |

Your key has **no Gemini voice models**, so speech-to-text and the voice run **locally**. Bonus: they are free
and have no network delay.

### 9.3 Step 1: Speech-to-text WHILE you talk (`backend/intelligence/asr.py`)

* The model is a **streaming Zipformer transducer** (73 MB). "Streaming" means it can take audio piece by piece
  and keep a running guess of the words.
* Every 32 ms audio chunk goes to it **while you are still talking**, on a separate thread so the server never
  freezes. When you stop, almost all the work is already done.
* Every 300 ms, the current guess is sent to the browser as a **live caption** in your voice bubble.
* The model outputs `WHAT AM I HOLDING`, so we tidy it to `What am I holding?`.

**Lesson learned:** we first used a smaller 20M-parameter model. It kept losing the first words ("What device am I
holding" became "I holding"). We compared three models on the same questions and switched to the one that got
them all right. Later, the benchmark showed the **last** syllable was sometimes cut ("holding" → "hold"). The
model needs a bit of silence after the last word, so we raised the silence we add at the end from 0.4 s to 0.8 s.
Exact transcripts went from 11 to 17 of 25.

### 9.4 Step 2: What the AI is told (`backend/intelligence/context_manager.py`)

For every question, Gemini gets:

```
SYSTEM RULES   "You are a voice assistant that can see… answer in 1–2 short spoken sentences, no lists…"
HISTORY        the last 8 questions and answers          ← so "What is ITS purpose?" works
VISUAL CONTEXT the Phase 2 memory as text: current view, objects, recent changes, seen earlier
CHANGES        "Changed since the user's previous question: appeared: ball"
QUESTION       "USER SAID: What is its purpose?"
```

* **Text, not images, by default:** the camera description was prepared in the background (Phase 2), so it costs
  nothing at question time.
* **The image is attached only** when the scene *really* changed and has no description yet, because the image
  costs +450 ms. The first version attached it too often (11 of 25 questions), because a tiny head movement
  when you start talking created a "re-check" keyframe. Now re-check keyframes don't count, and the image is
  attached 0 of 25 times.
* Memory is kept **per chat** (the sidebar chats), so switching chats keeps the right conversation.

### 9.5 Step 3: Streaming answer → speakable pieces (`backend/intelligence/llm.py`, `pipeline.py`)

Gemini sends the answer in pieces ("You're holding", " a smartphone,", " which is…"). We don't wait for the end:

* The text is shown in the chat as it arrives (typing effect).
* A **text chunker** cuts it into pieces that can be spoken. The **first piece** may end at a comma once it is
  24+ characters long, so the first sound comes sooner. After that, whole sentences.

### 9.6 Step 4: Voice, piece by piece (`backend/intelligence/tts.py`)

* Each piece goes into a **queue**. A separate task takes pieces from the queue and turns them into audio with
  the Piper voice (~40–100 ms per sentence).
* This is **pipelining**: while piece 1 is being spoken, Gemini is still writing piece 3 and Piper is making piece 2.
* The audio is cut into **200 ms chunks** and sent to the browser as binary WebSocket messages (kind = 3), with
  the **turn number** in the header.

### 9.7 Step 5: Gap-free playback in the browser (`frontend/app.js`, `player`)

* Each chunk is scheduled to start exactly when the previous one ends (Web Audio API), so there are no gaps or clicks.
* Sound starts with the **first** chunk; the rest of the answer is still being made.
* Chunks with an **old turn number** are ignored, so an old, replaced answer can never play.
* When the answer is done, the browser keeps a copy so you can **replay** it (▶ button).

### 9.8 The big trick: speculative early start

The end of a question is only **confirmed** after **400 ms of silence** (the Phase 1 rule). Waiting for that wastes time, so:

```
you stop talking
   │ 160 ms silence  → take the transcript NOW and start Gemini + voice… but HOLD everything back
   │ (you keep talking?) → throw the early answer away, nothing was sent
   │ 400 ms silence  → end confirmed → RELEASE the held answer immediately
```

In the benchmark, the transcript was ready **~130 ms before** the end was even confirmed, and Gemini had a
150–250 ms head start.

### 9.9 Safety: echo guard

With laptop speakers, the microphone can hear the assistant's own voice. That would be transcribed as a new
question and answered, starting a loop. So: if a "question" arrives while the previous answer may still be
playing, and **60%+ of its words come from that answer**, it is ignored. Headphones are still best.

### 9.10 How we measure (honestly)

| Mark | Where | Meaning |
|---|---|---|
| speech end | browser clock | capture time of the audio chunk that confirmed you stopped |
| final transcript, first AI text, first piece, first voice chunk, first audio sent | server | each step's time, relative to the speech end |
| **TTFAB** | browser clock | first answer audio byte arrived − speech end |
| **First sound** | browser clock | when the first chunk is actually heard (includes the speaker's output delay) |

Both TTFAB ends are measured on the **same clock** (the browser's), so the result is exact. Every answer is saved in
`reports/turns.jsonl`.

`tools/turn_benchmark.py` is a robot user: it speaks 25 questions (generated with the Mac's voice) in real time
while showing a fake webcam of someone holding a phone, and writes `reports/phase3_benchmark.md`.

### 9.11 The honest result

| | Median | Best | Worst | Under 500 ms |
|---|---|---|---|---|
| Run 1 | 946 ms | 484 ms | 3856 ms | 3 / 25 |
| Run 2 (after fixes) | 1113 ms | 543 ms | 1678 ms | 0 / 25 |
| Final settings (after the optimisation round) | 668 ms | 406 ms | 908 ms | 5 / 25 |

**Why not under 500 ms?** Almost all the time is **Gemini thinking of its first word** (median ~840 ms after the
end of speech). Our own steps are fast: the transcript is ready *before* the end is confirmed, and the voice takes
~100 ms. Gemini also got slower during the day: one-line questions took ~560 ms in the morning and ~900 ms in the
evening, with "high demand" errors. Run 2 was slower than run 1 because of this, not because of our fixes.

To really get under 500 ms we would need a **faster answer model**: for example a very fast cloud service (Groq)
or a small model running on the laptop (Ollama). That is a decision still to make.

### 9.12 Optimisation round (your 5 prompts)

We checked five improvement ideas against the code, kept what helped, and measured before and after.

| Idea | What we found / did | Effect |
|---|---|---|
| 1. Early answer from partial transcripts | Already existed (early start at a 160 ms pause). **Added:** the early answer is only released if the **final transcript has the same words**; otherwise it is thrown away and the real question is answered. Early starts only when the words look like a finished question (not ending in "the", "of", "and"…), at most 3 per question. | **Correctness**: it caught "objec" vs "object" and "funds" vs "funs" and answered the right question. Fewer wasted Gemini calls. |
| 2. Faster Gemini | Tested 4 models side by side: `3.5-flash-lite` is fastest (543 ms vs 1085–1259 ms). A shorter prompt made **no difference** (the prompt is only ~150 tokens), so we kept it. **Added: hedged request** (no text after 750 ms → ask again, first reply wins; an early error → instant retry) and a **stall flush** (if Gemini pauses after its first words, speak them). | Slow tail cut: **p95 1074 → 869 ms, worst 1709 → 908 ms** |
| 3. Piper voice | Already persistent, queued, in memory, ordered, cancellable. Added a timing stat (`tts_piece_ms`). | No change needed (~40–100 ms per piece) |
| 4. Chunk size / playback | Each piece is made in one go, then sent as chunks right away, so a smaller chunk doesn't make the first byte faster. The browser starts the first chunk 5 ms ahead. | No change needed |
| 5. Vision independent | Already independent; Gemini Vision errors during the benchmark never affected an answer. | No change needed |

**Honest result:** the median stayed about the same (625 → 668 ms; it moves by ±100 ms between runs because of
Gemini), and **20% of answers were under 500 ms both before and after**. Only a faster answer model would move
the median below 500 ms.

**Learning:** in a real system, *averages* are often set by the slowest outside service. What you can still
control is the **tail** (the slow cases) and **correctness** (never answering the wrong question).

### 9.13 Testing

* **19 automatic tests** (`tests/test_phase3.py`) cover the text chunker, echo check, transcript tidy-up,
  conversation memory, the real speech-to-text and voice models, the early start (held, released, or thrown
  away), follow-up questions, repeated questions, a new question replacing an unfinished answer, errors, and a
  full WebSocket run.
* The tests use a **fake AI**, so they are free and never call Gemini. A `tests/conftest.py` file blanks the
  API keys during tests.

---

## 10. Phase 4: Interrupting the assistant (barge-in)

### 10.1 The goal

People interrupt each other all the time: *"Stop, just give me the short answer."* A good voice assistant must
**stop talking immediately** when you start speaking, forget the rest of what it was going to say, and listen.
The assignment asks for the stop to take **less than 150 ms**.

### 10.2 When does it count as an interruption?

The microphone and speech detection (Phase 1) **never stop**, even while the assistant talks. When the VAD
confirms you started speaking (160 ms of speech, so a cough or click doesn't count), the server asks:
**is an answer still running?**

| Situation | Interruption? |
|---|---|
| The answer is still being written by Gemini ("thinking") | ✅ yes |
| The answer's audio is still playing in the browser | ✅ yes |
| The answer finished playing (the browser reported "ended") | ❌ no, it's simply your next question |

The browser tells the server when an answer's audio **starts** and **ends** playing (`playback` messages). If a client
doesn't report it (like our robot benchmark), the server estimates it from the audio length.

### 10.3 What happens in those few milliseconds (`backend/streaming/pipeline.py`)

```
VAD: "you started speaking" + an answer is running
   │
   ├─ 1. send "barge_in" on the URGENT lane      → browser stops the sound NOW
   ├─ 2. delete that answer's audio still queued on the server
   ├─ 3. cancel the Gemini stream + the Piper voice task
   ├─ 4. remember the cut answer as "interrupted" in the conversation
   └─ 5. your new words are already being transcribed → next turn as usual
```

**Why an "urgent lane"?** All messages to the browser go through one queue (`backend/streaming/outbox.py`). If the
stop message waited at the back, behind audio chunks, the assistant would keep talking. So the queue has two lanes:
urgent messages **overtake** everything.

**Why delete queued audio?** Any audio of the old answer that hasn't left the server yet is thrown away, so it can't
arrive late.

### 10.4 In the browser (`frontend/app.js`)

* On `barge_in`, the player **stops all scheduled sound at once** and forgets the current turn.
* Every audio chunk carries its **turn number**. Chunks of an interrupted turn are **ignored** and counted; that count
  must stay 0. Old audio can never play.
* The answer bubble is greyed out: *"stopped – interrupted by you in 5 ms"*.
* The browser measures the **cancellation time** and reports it: *time the sound stopped − capture time of the
  audio chunk that confirmed your speech*. Both are on the browser's own clock, so the result is exact.

### 10.5 Understanding "Stop. Give me only the short answer."

After an interruption, the conversation memory contains the cut answer marked **[interrupted]**, and Gemini gets a
note: *"the user just interrupted your answer to '…'"*. A new rule in its instructions says: if they ask for a shorter
answer, answer **the interrupted question** again in one sentence.

**Bug we found with the benchmark:** later in a long test session, Gemini started giving one-sentence answers even to
"tell me a long story". Those answers had **finished generating** but were **still playing** when the robot
interrupted. The sound stopped correctly, but the memory didn't record the interruption (the answer was already
"done"), so Gemini replied just "Got it." Fixes:
1. An interruption during playback now marks the answer interrupted, even if generation had finished.
2. The instructions now say: stories, lists and explanations get several sentences, even if earlier answers were short.

After the fix, **20 of 20** "short answer" follow-ups were correct one-sentence answers to the interrupted question.

### 10.6 Echo: the main risk

With laptop **speakers**, the microphone can hear the assistant's own voice. The VAD can't tell whose voice it is, so
the assistant might **interrupt itself**. Protections:
* Chrome's built-in **echo cancellation** (switched on for the microphone) removes most of it.
* If the "interruption" turns out to be the assistant's own words, the echo guard (Phase 3) ignores it.
* **Headphones** solve it completely: use them for the demo.
* `BARGE_IN=0` in `.env` switches barge-in off.

### 10.7 Results (20 interruptions, real Gemini, `tools/bargein_benchmark.py`)

| What | Median | Worst |
|---|---|---|
| **Cancellation time** (speech confirmed → sound stopped) | **4.8 ms** | 6.1 ms |
| From the first moment you spoke (includes the 160 ms confirmation) | 165 ms | 166 ms |
| Gemini + voice cancelled on the server | 3.2 ms | 4.5 ms |
| Under 150 ms | **20 / 20** | |
| Old audio received after the stop | **0 chunks** | |

This was measured on one laptop (localhost). In the browser, the sound also needs one tiny audio buffer plus the
speaker's output delay (usually 10–40 ms) to go silent, and over Wi-Fi add a few ms of network time. That's still far
below 150 ms.

### 10.8 Fixing wrong transcripts (found in your real test)

In your Chrome test, *"Can you tell me about the India vs Sri Lanka match today?"* became *"India was says
streama"*, and Gemini answered nonsense. The cause was the **speech model**: it was trained mostly on American
audiobook voices, so it struggled with Indian-accented English and a laptop microphone.

**How we chose a fix, by measuring:** we generated 42 test questions with the Mac's **Indian-English voices**
(Aman, Rishi, Tara), added background noise, and compared 5 models:

| Model | Words wrong | Time per question |
|---|---|---|
| Zipformer (old) | 15.3 % | 90 ms |
| Whisper base | 6.1 % | 134 ms |
| Whisper small | 5.4 % | 426 ms (too slow) |
| Moonshine base | 6.8 % | 53 ms (but worse with more noise: 11.6 %) |
| **Parakeet 0.6B** | **5.8 %** (hard test 7.0 %) | **84–97 ms** |

**The fix: two models working together.** The old streaming model stays for the **live captions** (fast, but only
a preview). **Parakeet** makes the **final transcript** that Gemini answers. It runs at the 160 ms pause and takes
~85 ms, so it's ready before the 400 ms end of speech, and the answer isn't delayed.

We also found that **Chrome was using an old cached `app.js`** (the Barge-in tile still said "Phase 4"). The server
now tells the browser to re-check the page files on every load.

**Not fixable with speech models:** Gemini has no internet access here, so questions about *today's* match can't be
answered with current facts.

### 10.9 Testing

* **9 automatic tests** (`tests/test_phase4.py`): the urgent queue and audio deletion, interrupting while speaking and
  while thinking, no interruption after the answer ended, the playback estimate, **5 interruptions in a row without
  mixed answers**, the on/off switch, interrupting a finished answer that is still playing, and a full WebSocket run
  with the real speech-to-text.
* We also checked that closing the browser tab **in the middle of an answer** shuts the session down cleanly on
  the real server.

---

## 11. The complete flow, start to finish

```
1.  You run:  python run.py
2.  run.py → checks/creates .venv → starts FastAPI server → opens Chrome at 127.0.0.1:8000/?new=1
3.  Page loads → new empty chat → presence connection says "a tab is open"
4.  You press START → browser asks for camera + mic → you allow
5.  WebSocket opens → browser sends "hello" → server creates a Session → replies "ready"
6.  Every 32 ms:  mic chunk → [header + 512 samples] → server → audio queue → Silero VAD
7.  Every 125–500 ms: camera frame → [header + JPEG] → server → video queue → decode → frame filter
8.  You start talking → VAD: speech_start → top pill shows "You're speaking" + server re-checks the camera view
    …while you talk: speech-to-text runs on every chunk → live captions in your voice bubble
9.  You stop talking: after 160 ms of silence → transcript snapshot → Gemini + voice start early (held back)
10. After 400 ms of silence → VAD: speech_end → voice bubble shows what you said → held answer released
11. Answer text streams into the chat; voice chunks (200 ms) play in the browser as they arrive
12. Browser measures TTFAB + first sound → reports them to the server → saved in reports/turns.jsonl
13. Scene changes → keyframe → Gemini describes it → memory updated → panel (chat card only at the start)
14. Every second → server sends stats (queues, drops, latency, answer timings) → right panel numbers
15. You talk while it answers → barge_in (urgent) → sound stops in ~5 ms → AI work cancelled → your new turn
16. You press STOP → camera/mic off → session closed cleanly
17. You close the tab → 5 s later → server stops by itself
```

---

## 12. Problems we hit and how we fixed them

These are worth learning from: real engineering is mostly finding and fixing problems like these.

| Problem | Cause | Fix |
|---|---|---|
| Audio chunks got dropped in a burst test (72 of 255) | The VAD ran in a background thread, and switching threads was slower than the model itself | Run the VAD directly, in small batches of 16, giving other tasks a turn between batches |
| "No close frame received" error | The server didn't close the WebSocket politely | Send a proper close (code 1000) |
| Server could stop during a live session | Auto-shutdown only counted open tabs | Also require "no active sessions" |
| Mac: `PermissionError` when double-clicking | macOS blocks Terminal from reading the Documents folder | Run from the VS Code terminal; the script detects the problem and explains it |
| Recording started automatically | We had autostart | Removed it, and added a **Start** button |
| Old chat opened on each launch | No "new chat" signal | `?new=1` creates a new chat on every launch |
| Extra keyframes while moving continuously | Max wait of 1.5 s was too short | Raised to 2 s |
| A finished vision task could end the whole session | The task-waiting logic ended on "first task finished" | Only end when the connection ends or a task crashes |
| `.env` comments crashed the settings | `0.5  # comment` was read as one value | The loader now strips comments |
| SSL error downloading the model on fresh Macs | python.org Python has no certificates | Use the `certifi` bundle |
| Repeated "Sees: ball" cards | The fresh check when you speak re-described the same scene | Only add a card when something changed |
| Scene cards appeared without any question | Every scene change added a card | One card at Start; later changes are shown with your next answer |
| No answer after a question | Answers are Phase 3 | Built Phase 3 |
| Gemini with audio input took ~30 s | Audio questions are slow on this model | Local speech-to-text, Gemini gets text |
| First words of questions lost | The small 20M speech model | Compared 3 models, switched to the accurate one |
| Last syllable cut ("hold" instead of "holding") | Too little silence after the last word for the model | 0.4 s → 0.8 s of added silence |
| Camera image sent too often (+450 ms each) | Tiny head movements created "re-check" keyframes | Only real scene changes attach the image |
| Tests used the real Gemini key | Tests start the real server | `tests/conftest.py` blanks the keys; tests use a fake AI |
| Speech models would have been uploaded to GitHub (~140 MB) | `.gitignore` only covered `models/*.onnx` | Ignore the whole `models/` folder |
| Model download failed once (network hiccup) | No retry | The downloader now retries up to 4 times |
| A stop message could wait behind queued audio | One single outgoing queue | Urgent lane + delete the cancelled answer's queued audio |
| "Stop, short answer" got just "Got it." | Interrupting a *finished but still playing* answer wasn't remembered | Mark it interrupted anyway; clearer instructions |
| Test robot waited for the wrong turn | Turn numbers skip when an early start is dropped | Tests read the real turn numbers |
| Real speech recognised wrongly ("India was says streama") | Speech model trained on American audiobooks | Compared 5 models on Indian-English voices; Parakeet makes the final transcript (15.3 % → ~6 % word errors) |
| Browser ran old page code after an update | Chrome cached `app.js` | Server sends `Cache-Control: no-cache` |

---

## 13. Numbers we measured (all real, none made up)

### Phase 1

| What | Result |
|---|---|
| Audio chunks processed in the test | 286 / 286 (none lost) |
| VAD processing delay on the server | about 1 ms per chunk |
| Speech event reaching the browser | 1–5 ms |
| End-of-speech detection | about 384–400 ms of silence (by design: the 400 ms rule) |

### Phase 2: synthetic video, 10 runs

| What | Result |
|---|---|
| Real scene changes caught | **40 / 40 (100%)** |
| Wrong keyframes (flicker, passing hand, dark lens) | **0** |
| Frames filtered out | **97.9%** |
| Time from a change to its keyframe | 0.49 s average |
| Frame analysis time | 0.33 ms |
| Estimated image tokens | 787,000 → 10,000 (**−98.7%**) |
| Frames sent with dynamic fps | 56% of the fixed-rate amount |

### Phase 2: your real webcam, in Chrome

| What | Result |
|---|---|
| Frames analysed → keyframes | 134 → 7 (**94.8% filtered**) |
| Gemini calls / failures | 7 / 0 |
| Gemini response time (typical, p50) | **1.55 s** |
| Image tokens | 54,940 → 1,834 (**−96.7%**) |
| Analysis / decode per frame | 1.4 ms / 2.0 ms |

### Phase 3: 25 spoken questions, real Gemini (final settings)

| What (after the end of the question is confirmed) | Median | Best | Worst |
|---|---|---|---|
| Transcript ready | **−129 ms** (before the end!) | −176 ms | +46 ms |
| Gemini's first word | 512 ms | 240 ms | 811 ms |
| **TTFAB** (first answer audio byte) | **668 ms** | 406 ms | 908 ms |
| Under 500 ms | **5 / 25** (earlier runs: 3 / 25 and 0 / 25) | | |
| Questions heard exactly | 17 / 25 | | |

### Phase 4: 20 interruptions, real Gemini

| What | Median | Worst |
|---|---|---|
| **Cancellation time** (speech confirmed → sound stopped) | **4.8 ms** | 6.1 ms |
| Under 150 ms | **20 / 20** | |
| Old audio after the stop | **0** | |

> **Why is 1.5 s for Gemini OK when the target is 0.5 s?** Because the description happens **in the
> background, when the scene changes**, not when you ask a question. When you ask, the answer AI in Phase 3 reads
> the **already-prepared text**, so the vision delay is not on the critical path.

---

## 14. What comes next

All four phases are built and measured. Still open:

* **Decision: a faster answer model** to reach TTFAB < 500 ms (Groq cloud, a local Ollama model, or keep Gemini and
  report the real ~0.6–1.1 s).
* **Optional improvement round:** better transcript comparison, TTFAB measured from the actual end of speech to the
  first *audible* sound, all 8 stages in one table.
* **Final deliverables:** one combined benchmark report, final README, and the **demo video** (all 6 scenarios).

---

## 15. Glossary: words you should know

| Word | Meaning |
|---|---|
| **Frontend / Backend** | The browser part / the server part |
| **WebSocket** | A connection that stays open so both sides can send data anytime (like a phone call) |
| **FastAPI** | Python library for building web servers |
| **asyncio / async** | Python's way of doing many things "at once" without waiting on each one |
| **Task** | One async job running alongside others (audio task, video task…) |
| **Queue (bounded)** | A waiting line with a maximum length, so memory and delay can't grow forever |
| **Backpressure** | Slowing down or skipping when the receiver can't keep up |
| **Sample rate (16 kHz)** | How many sound numbers per second |
| **Chunk** | A small piece of audio (here 512 samples = 32 ms) |
| **VAD** | Voice Activity Detection: is someone speaking right now? |
| **Silero** | The small AI model we use for VAD |
| **ONNX** | A format that lets AI models run without big libraries like PyTorch |
| **State machine** | A system that is in one "state" at a time and switches by fixed rules |
| **Hysteresis** | Different thresholds to enter and to leave a state, so it doesn't flicker |
| **Pre-roll** | Audio kept from just *before* speech was confirmed |
| **Latency** | Delay, the time between cause and effect |
| **p50 / p95** | Median / the value 95% of measurements are below (p95 shows the "bad cases") |
| **Keyframe** | A frame we decided is important enough to send to the AI |
| **Histogram** | A count of how much of each colour is in the image |
| **Laplacian variance** | A number for image sharpness (higher = crisper) |
| **Token** | The unit AI models count and charge by (words or image pieces) |
| **VLM** | Vision-Language Model: an AI that understands images and text (Gemini here) |
| **JSON schema** | A fixed format we require the AI's answer to follow |
| **Context** | The background information we give an AI with a question |
| **TTFAB** | Time To First Audio Byte: from when you stop talking to when the reply sound starts (Phase 3 target < 500 ms) |
| **Barge-in** | Interrupting the assistant while it speaks (Phase 4) |
| **Urgent lane / priority queue** | A queue where important messages (like "stop") overtake the others |
| **Stale audio** | Audio from an answer that was already cancelled; it must never play |
| **Cancellation time** | From "your speech was confirmed" to "the assistant's sound stopped" |
| **.env** | A private file with settings and secret keys, never uploaded |
| **venv (.venv)** | A private folder of Python libraries just for this project |
| **Synthetic data** | Computer-generated test data where we know the right answer |
| **ASR** | Automatic Speech Recognition: speech → text |
| **LLM** | Large Language Model: the AI that writes the answer (Gemini) |
| **TTS** | Text-To-Speech: text → voice audio (Piper) |
| **Streaming** | Handling data piece by piece as it arrives, instead of waiting for all of it |
| **Pipelining** | Several steps working at the same time on different pieces (like a factory line) |
| **TTFT** | Time To First Token: how long the AI takes to produce its first word |
| **Speculative start** | Starting work before we're sure it's needed, and throwing it away if it isn't |
| **Transducer / Zipformer** | The type of speech-to-text model we use; it can work in streaming mode |
| **Echo** | The assistant's own voice coming back into the microphone from the speakers |
| **Turn** | One question and its answer |

---

## 16. How to explain this project in 1 minute

> "It's a real-time voice assistant that can see through the webcam. The browser streams the microphone in 32 ms
> chunks and camera frames over one WebSocket to a Python FastAPI server. On the server, the Silero VAD model
> detects exactly when you start and stop speaking, using a state machine so coughs and short pauses don't
> confuse it. For the camera, sending every frame to an AI would be slow and expensive, so we compare frames
> cheaply with OpenCV and only send a **keyframe** when the scene really changed and has become still. That
> filters about 95–98% of frames and cuts image tokens by about 97%, while still catching every real change in
> our tests. Gemini describes each keyframe in a fixed JSON format, and we keep a short text memory of what's
> visible and what changed. For answers, speech is turned into text on the laptop *while* you talk, Gemini
> writes the answer from your question, the conversation so far and that visual memory, and a local voice speaks
> it sentence by sentence while the rest is still being written. We even start the answer early, before we're
> sure you've finished, and throw it away if you keep talking. Our own steps take only a few hundred
> milliseconds; Gemini's first word is the slow part, so we measure about 1 second today instead of the 0.5 s
> target, and we report that honestly. You can also interrupt it at any moment: as soon as speech is confirmed, an
> urgent stop message overtakes all queued audio, the browser goes silent in about 5 ms, Gemini and the voice are
> cancelled, and the assistant answers your new words, remembering what it was interrupted on."
