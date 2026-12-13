# Work Done: Real-Time Multimodal Voice Agent

This document explains the assignment, how the system works, and what was built in each phase, including
the tools used and why.

**Contents**

1. [The problem statement](#1-the-problem-statement)
2. [The architecture: how everything fits together](#2-the-architecture-how-everything-fits-together)
3. [Tools and technologies at a glance](#3-tools-and-technologies-at-a-glance)
4. [Phase 1: Streaming the microphone and camera, detecting speech](#4-phase-1-streaming-the-microphone-and-camera-detecting-speech)
5. [Phase 2: Choosing important camera frames and remembering what was seen](#5-phase-2-choosing-important-camera-frames-and-remembering-what-was-seen)
6. [Phase 3: Answering out loud, as fast as possible](#6-phase-3-answering-out-loud-as-fast-as-possible)
7. [Phase 4: Interrupting the assistant (barge-in)](#7-phase-4-interrupting-the-assistant-barge-in)
8. [How the work was tested and measured](#8-how-the-work-was-tested-and-measured)
9. [Final results](#9-final-results)
10. [Limitations and possible improvements](#10-limitations-and-possible-improvements)
11. [Glossary](#11-glossary)

---

## 1. The problem statement

### What was asked

Build a voice assistant that runs in a web browser and can **see**, **listen** and **speak**:

* It watches the user through the **webcam**.
* It listens to the user through the **microphone**.
* When the user asks a question, it **answers out loud**, using what it sees and what was said before.
* It must be **fast**: the first sound of the answer should come **less than 500 ms** after the user stops
  speaking. This is called **TTFAB** (Time To First Audio Byte).
* The user must be able to **interrupt** it while it speaks, and it must stop in **less than 150 ms**.

### The four phases

| Phase | Name in the assignment | In simple words |
|---|---|---|
| 1 | Streaming Ingestion & VAD Pipeline | Send live microphone audio and camera images to the server, and detect when the user starts and stops speaking |
| 2 | Dynamic Visual Buffering & Token Optimization | Do not send every camera image to the AI. Pick only the important ones, and keep a short memory of what was seen |
| 3 | Pipelined Streaming Inference (VLM + TTS) | Turn speech into text, get an answer from the AI, and speak it. Every step must stream, so the answer starts before it is complete. Target: TTFAB < 500 ms |
| 4 | Interruption Handling (barge-in) | If the user speaks while the assistant is talking, stop the audio and cancel all work in less than 150 ms, then answer the new question |

### The demo scenarios the system must handle

1. **Visual understanding:** show a phone and ask "What device am I holding?"
2. **Visual change:** show a bottle, then a laptop, and ask what is visible now. The answer must use the new view.
3. **Conversation memory:** ask "What object am I holding?", then "What is its purpose?" The assistant must know what "its" means.
4. **Streaming:** ask for a long answer. The assistant must start speaking before the whole answer is generated.
5. **Barge-in:** while it gives a long answer, say "Stop. Give me only the short answer." It must stop and answer briefly.
6. **Continuous use:** many questions and interruptions without restarting.

### Rules given with the assignment

* Use Python (FastAPI, WebSockets, asyncio) for the server.
* Keep API keys secret: never put them in the browser code.
* Use bounded queues, handle errors, and support cancellation.
* Measure everything with timestamps, and **never invent benchmark numbers**.
* Deliver a README, setup instructions, a benchmark report, architecture documentation and a demo video.

---

## 2. The architecture: how everything fits together

The system has two halves: the **browser** (what the user sees) and the **server** (a Python program on the same
computer). They talk over one **WebSocket**, a connection that stays open so both sides can send data at any time.

### The complete flow

```
                               BROWSER (frontend/)
   +-----------------------------------------------------------------------------+
   |  Microphone                  Webcam                      Speaker            |
   |      |                          |                            ^              |
   |  AudioWorklet: 16 kHz,      Canvas: JPEG image,         Player: plays each   |
   |  pieces of 32 ms            2 to 8 per second           200 ms audio piece   |
   +------|--------------------------|----------------------------|--------------+
          |  audio                   |  images                    |  answer audio + text
          v                          v                            |
   ================================= WEBSOCKET ===================|===============
          |                          |                            |
          v                          v                            |
                               SERVER (backend/)                  |
   +--------------------------+  +-------------------------------+|--------------+
   | PHASE 1                  |  | PHASE 2                       ||              |
   | Speech detection         |  | Camera filter (OpenCV)        ||              |
   | (Silero VAD)             |  | skip same / moving / dark     ||              |
   | "speech started/ended"   |  |          |                    ||              |
   +-----|--------------------+  |   keyframes only (about 5%)   ||              |
         |                       |          |                    ||              |
         v                       |   Gemini describes the image  ||              |
   +--------------------------+  |          |                    ||              |
   | PHASE 3                  |  |   Visual memory (short text)  ||              |
   | Speech-to-text (local)   |  +----------|--------------------+|              |
   |        |                 |             |                     |              |
   |        v                 |             |                     |              |
   | Context: question +  <---|-------------+                     |              |
   | visual memory + chat     |                                   |              |
   |        |                 |                                   |              |
   |        v                 |                                   |              |
   | Gemini writes the answer |                                   |              |
   | (streamed)               |                                   |              |
   |        |                 |                                   |              |
   |        v                 |                                   |              |
   | Text cut into sentences  |                                   |              |
   |        |                 |                                   |              |
   |        v                 |                                   |              |
   | Text-to-speech (Piper) --|-----------------------------------+              |
   +--------------------------+                                                  |
   | PHASE 4: if the user speaks while an answer is running:                     |
   |   send "stop" to the browser first, delete queued audio, cancel Gemini and  |
   |   Piper, then handle the new question                                       |
   +-----------------------------------------------------------------------------+
```

### What happens when you ask a question, step by step

1. You press **Start**. The browser asks for camera and microphone permission and opens the WebSocket.
2. Every 32 ms, a small piece of microphone audio is sent to the server.
3. Several times per second, a camera image is sent. The server keeps only images where something changed and
   asks Gemini to describe them. The description is saved in the visual memory.
4. You start speaking. The server detects it and starts turning your speech into text immediately.
5. You pause. After 160 ms of silence the server already prepares the answer in the background, but holds it back.
6. After 400 ms of silence your question is confirmed as finished. The prepared answer is released.
7. Gemini's answer arrives piece by piece. Each sentence is turned into speech and sent to the browser right away.
8. The browser plays the first piece while the rest is still being generated.
9. If you speak while it is talking, the assistant stops at once and listens to you.

The detailed diagrams (with every message) are in [reports/architecture.md](reports/architecture.md).

---

## 3. Tools and technologies at a glance

| Tool | Used in | What it does in this project |
|---|---|---|
| HTML, CSS, JavaScript | Browser | The chat page, camera/microphone access, sending data, playing audio |
| Web Audio API (AudioWorklet) | Phase 1, 3 | Records microphone audio in small pieces; plays the answer audio without gaps |
| WebSocket | All phases | One open connection that carries audio, images and replies both ways |
| Python + FastAPI + uvicorn | All phases | The web server |
| asyncio | All phases | Lets the server do many things at once (audio, video, AI calls) without waiting |
| NumPy | Phase 1, 2 | Audio and images are just arrays of numbers |
| Silero VAD (on ONNX Runtime) | Phase 1 | Decides whether each 32 ms of audio contains speech |
| OpenCV | Phase 2 | Compares camera images quickly to find real changes |
| Google Gemini (`gemini-3.5-flash-lite`) | Phase 2, 3 | Describes camera images; writes the answers |
| sherpa-onnx: Zipformer and Parakeet | Phase 3 | Speech-to-text on the user's computer |
| Piper (voice `en_US-lessac-medium`) | Phase 3 | Text-to-speech on the user's computer |
| pytest | Testing | 58 automatic tests |

Why some tools run **locally** (on the computer) instead of in the cloud: they are free, they have no network delay,
and we measured that the cloud alternatives were much slower. For example, sending audio to Gemini took about
30 seconds, while local speech-to-text takes about 85 ms.

---

## 4. Phase 1: Streaming the microphone and camera, detecting speech

### Goal

Send live audio and camera images from the browser to the server without delay, and detect exactly when the user
starts and stops speaking. Everything in later phases depends on this.

### How it works

**In the browser:**

1. `getUserMedia()` asks the user for camera and microphone access.
2. An **AudioWorklet** (a small program that runs on the browser's audio thread) converts the microphone sound to
   16,000 samples per second and cuts it into pieces of 512 samples, which is 32 ms of sound.
3. Each piece is sent immediately. Nothing is buffered on the browser side.
4. Camera images are drawn onto a hidden canvas, compressed to JPEG and sent. If the network is busy, an image is
   skipped instead of piling up, because old images are useless in real time.

**The message format:** every binary message starts with a small 13-byte header:

| Part | Size | Meaning |
|---|---|---|
| kind | 1 byte | 1 = audio, 2 = camera image, 3 = answer audio |
| number | 4 bytes | counts the messages, so missing ones can be noticed |
| time | 8 bytes | when the browser captured it, used to measure delays |

**On the server:**

1. Each browser connection gets its own **Session**, which runs several tasks at the same time: receiving,
   audio processing, video processing and sending.
2. Audio and video go into **bounded queues** (queues with a maximum size: about 2 s of audio, and 2 images).
   If a queue is full, the oldest item is dropped and counted. This stops delays from growing without limit.
3. For video, only the newest image matters, so newer images replace older ones.

**Speech detection (VAD):** every 32 ms piece of audio gets a score from 0 to 1 from the **Silero VAD** model:
"how likely is this speech?". Rules turn the scores into clean events:

| Rule | Value | Reason |
|---|---|---|
| Speech starts when the score is above | 0.5 for 160 ms | coughs and clicks are ignored |
| Speech ends when the score is below | 0.35 for 400 ms | short pauses between words do not end the sentence |
| Audio kept from before the start | 300 ms | the first word is not cut off |

Using a lower number to end speech than to start it (0.35 vs 0.5) is called **hysteresis**. It stops the state
from flickering on and off.

### Tools used in this phase

| Tool | Why it was chosen | How it relates to the assignment |
|---|---|---|
| AudioWorklet | Runs on its own thread, so audio never stutters, and lets us send 32 ms pieces | "Process incoming audio in small chunks, avoid unnecessary buffering" |
| WebSocket | Stays open, works both ways, low overhead | "Stream audio to the backend through WebSocket or WebRTC" |
| FastAPI + asyncio | Required stack; handles many streams at the same time | "Reliable asynchronous communication" |
| Silero VAD on ONNX Runtime | Accurate, only 2 MB, about 1 ms per piece; ONNX means no big PyTorch install | "Voice Activity Detection, speech start and end detection" |
| Bounded queues | Delay and memory can never grow without limit | "Use bounded queues to prevent unlimited buffering" |

### Results

| Measurement | Result |
|---|---|
| Audio pieces received and processed in the test | 286 of 286 (none lost) |
| Speech detection time per 32 ms piece | about 1 ms |
| Time for a speech event to reach the browser | 1–5 ms |
| End of speech is confirmed after | 384 ms of silence (the 400 ms rule) |

### Problems found and fixed

* **Audio pieces were dropped in a burst test** (72 of 255). Running the VAD in a separate thread was slower than
  the model itself. It now runs directly, in small batches.
* **Recording started automatically** when the page opened. A **Start** button was added.
* **The server could stop during a session** when the tab was closed. It now waits until no session is active.

---

## 5. Phase 2: Choosing important camera frames and remembering what was seen

### Goal

The camera sends several images per second. Sending every image to the AI would be slow and expensive, and most
images are almost identical. The goal is to send **only images where something really changed**, and to keep a
short memory of what was seen so that questions can be answered without sending images again.

### How it works

**Step 1: compare each image cheaply (about 1.4 ms).** OpenCV shrinks the image to 160 pixels wide, converts it to
grey and blurs it slightly to remove camera noise. Then it compares it with the last chosen image (the
**keyframe**) in two ways:

* **Pixel change:** what share of the pixels changed a lot. More than 10 % means the layout changed.
* **Colour change:** a colour histogram (how much of each colour is present) is compared. A big difference means
  new things appeared.

Brightness is cancelled out, so a light flicker or the camera's auto-exposure does not count as a change.

**Step 2: decide whether to keep it.**

| Situation | Decision |
|---|---|
| Image looks the same as the keyframe | skip |
| Something changed but is still moving | wait |
| The scene is still again for 0.4 s | keep the **sharpest** of the still images as the new keyframe |
| A hand passed through and the scene went back to how it was | skip, nothing really changed |
| Very dark image (lens covered) | skip |
| Things keep moving for 2 s | keep the sharpest image anyway |

**Step 3: adjust the camera speed.** The server tells the browser how many images to send: 8 per second while
the scene changes, 4 normally, and 2 when nothing has changed for 4 seconds.

**Step 4: describe the keyframe with Gemini.** Only keyframes are sent to Gemini, resized to 512 pixels. Gemini
returns a fixed format (JSON): a short summary, the objects, the main object, the activity and any visible text.
Only one request runs at a time. If a newer keyframe arrives, it replaces the waiting one, and an older answer can
never overwrite a newer one.

**Step 5: keep a visual memory.** The memory holds the current scene, every object seen with the time it was seen,
and a list of changes such as "appeared: laptop, disappeared: bottle". It is turned into a few lines of text, for
example:

```
CURRENT VIEW (checked 2s ago): A person holds a black smartphone at a table.
Main object: phone
Visible objects: phone, hand, table
RECENT CHANGES: [12s ago] appeared: phone
SEEN EARLIER: bottle (40s ago)
```

This text is what the answer model receives in Phase 3. Text is small and quick to send, unlike images.

**Step 6: a fresh look when the user speaks.** When the user starts talking, the newest image is checked again with
more sensitive limits, so the memory is up to date by the time the question is finished.

### Tools used in this phase

| Tool | Why it was chosen | How it relates to the assignment |
|---|---|---|
| OpenCV | Fast standard library for resizing and comparing images | "Frame difference detection, image resizing" |
| Colour histogram + pixel difference | Cheap but reliable way to see real changes and ignore noise | "Scene change detection, redundant frame filtering" |
| Laplacian sharpness | A number for how sharp an image is, to avoid sending blurry images | Better images for the AI |
| Dynamic frame rate | Fewer images when nothing happens saves bandwidth and CPU | "Dynamic frame sampling" |
| Gemini Vision with a JSON format | Gives the same structure every time, easy to store | "Visual context extraction" |
| Visual memory as text | Much smaller than images, ready instantly at question time | "Token optimization, compact visual memory" |

### Results

To prove the filter works, we needed to know the right answer. So we made a **synthetic test video**: a 24-second
fake desk scene with a script (a bottle, a hand swapping it for a laptop, light flicker, a hand passing through, a
phone, a covered lens), plus camera noise. We know exactly when the scene really changed (4 times).

| Measurement (test video, 10 runs) | Result |
|---|---|
| Real scene changes caught | 40 of 40 |
| Wrong keyframes (flicker, passing hand, covered lens) | 0 |
| Images filtered out | 97.9 % |
| Delay from a change to its keyframe | 0.49 s on average |
| Image tokens: every image vs keyframes only | 787,000 → 10,000 (about 98.7 % saved) |

| Measurement (real webcam in Chrome) | Result |
|---|---|
| Images analysed → keyframes | 134 → 7 (94.8 % filtered) |
| Gemini description time | about 1.5 s, in the background |
| Image tokens | 54,940 → 1,834 (about 96.7 % saved) |

The 1.5 s description time does not slow down answers, because it happens in the background when the scene changes,
not when the user asks.

### Problems found and fixed

* **Scene cards appeared in the chat all the time.** Now one card appears at the start, and later changes are
  mentioned with the next answer ("Changed since your last question: ...").
* **"Now holding: person" appeared in the change list.** People, faces and hands are no longer counted as held objects.

---

## 6. Phase 3: Answering out loud, as fast as possible

### Goal

When the user finishes a question, answer it out loud, using the camera memory and the conversation so far.
The first sound should come **within 500 ms**.

An answer needs three steps: **speech → text**, **text → answer**, **answer → speech**. If each step waited for the
previous one to finish completely, it would take several seconds. So every step works on small pieces and passes
them on immediately. This is called **pipelining**.

### How it works

**Step 1: speech to text, while the user is still talking.** Two models run on the user's computer:

* **Zipformer** (streaming) turns audio into words while the user speaks, for the **live captions** in the chat.
* **Parakeet** (more accurate) makes the **final text** of the question when the user pauses. It takes about 85 ms.

**Step 2: build the question for the AI.** Gemini receives:

```
Instructions    "You are a voice assistant that can see... answer in 1-2 short spoken sentences..."
History         the last 8 questions and answers (so "its" can be understood)
Visual memory   the text from Phase 2
Changes         what changed in the camera view since the previous question
Question        what the user said
```

The camera image is only attached when the scene really changed and has no description yet, because an image adds
about 450 ms.

**Step 3: Gemini streams the answer.** The text arrives in small pieces and is shown in the chat as it arrives.

**Step 4: cut the text into speakable pieces.** The first piece can end at a comma (so speaking starts sooner); after
that, whole sentences.

**Step 5: text to speech.** Each piece goes into a queue. The **Piper** voice turns it into audio in about 40–100 ms,
and the audio is sent in 200 ms parts.

**Step 6: playback in the browser.** Each audio part is scheduled to start exactly when the previous one ends, so
there are no gaps. Playback starts with the first part while Gemini is still writing the rest.

### Tricks used to save time

| Trick | What it does | Time saved |
|---|---|---|
| Early start | After 160 ms of silence, the answer is already prepared but held back. If the user keeps talking it is thrown away; if the end is confirmed at 400 ms, it is released at once | about 150–250 ms |
| Transcript check | The held answer is only used if the final text has the same words as the early text, so the assistant never answers the wrong question | (correctness) |
| Text instead of images | The visual memory is text that was prepared earlier | about 450 ms |
| Second request | If Gemini sends nothing for 750 ms, the same request is sent again and the faster reply is used | cuts the slowest cases |
| Speak when Gemini pauses | If Gemini stops after its first words, those words are spoken instead of waiting | cuts the slowest cases |
| Echo guard | If the microphone hears the assistant's own voice, it is not treated as a new question | (prevents loops) |

### Tools used in this phase

| Tool | Why it was chosen | How it relates to the assignment |
|---|---|---|
| sherpa-onnx Zipformer | Streams text while the user talks, very fast | "Speech recognition" (live captions) |
| sherpa-onnx Parakeet 0.6B | Most accurate fast model in our test with Indian-English voices | "Speech recognition" (final text) |
| Gemini `gemini-3.5-flash-lite` | Fastest Gemini model we measured (about 0.5 s to the first word), supports streaming | "Multimodal reasoning, streaming LLM generation" |
| Text chunker | Speaks sentence by sentence instead of waiting for the full answer | "Incremental text processing" |
| Piper voice | Runs locally, about 40–100 ms per sentence, no key needed | "Streaming TTS" |
| Web Audio scheduling | Gap-free playback, starts with the first piece | "Chunk-based audio playback" |
| Conversation memory | Keeps the last 8 question-answer pairs per chat | Scenario 3 ("What is its purpose?") |

**How the tools were chosen:** by measuring first.

| Option tested | Result | Decision |
|---|---|---|
| Send the question as audio to Gemini | about 30 s | rejected |
| Send the question as text to Gemini | 0.4–1.2 s to the first word | used |
| Four Gemini models compared | `3.5-flash-lite` was about twice as fast as the others | used |
| Five speech-to-text models on Indian-English voices | old Zipformer 15.3 % word errors, Parakeet about 6 % | Parakeet for the final text |

### Results (25 spoken questions, real Gemini)

| Measurement (from the moment the question is confirmed finished) | Median | Best | Worst |
|---|---|---|---|
| Final text of the question ready | already 129 ms before | | |
| Gemini's first word | 512 ms | 240 ms | 811 ms |
| **First answer audio (TTFAB)** | **668 ms** | **406 ms** | **908 ms** |
| Answers under 500 ms | 5 of 25 | | |

These numbers were measured before Parakeet replaced the old speech model for the final text. Parakeet runs
during the pause and is ready before the question is confirmed, so the timing should stay about the same, but this
has not been re-measured yet.

**The target of 500 ms was not met.** Gemini alone needs about 0.5 s to send its first word, and its speed changes
during the day (earlier runs on the same day had medians of 946 ms and 1113 ms). All our own steps together take
about 0.15 s. To get below 500 ms, a faster answer model would be needed.

### Problems found and fixed

* **The first words of questions were lost** with a small speech model. We compared three models and switched.
* **The last syllable was cut** ("holding" became "hold"). The model needed more silence at the end; this was raised
  from 0.4 s to 0.8 s.
* **The camera image was sent too often** (11 of 25 questions, +450 ms each). Small head movements created extra
  keyframes. Now only real scene changes attach the image (0 of 25).
* **Real speech was recognised badly** in the browser test ("India vs Sri Lanka" became "India was says streama").
  After comparing five models, Parakeet now makes the final text.
* **Chrome used an old copy of the page code** after an update. The server now tells the browser to check for new files.

---

## 7. Phase 4: Interrupting the assistant (barge-in)

### Goal

If the user starts speaking while the assistant is answering, the assistant must stop **at once** (within 150 ms),
throw away the rest of the answer, and answer the new words.

### How it works

The microphone and speech detection keep running while the assistant speaks. When the user's speech is confirmed
(160 ms, so a cough does not count), the server checks whether an answer is still being written or still playing.
If yes, it does four things immediately:

1. **Sends a "stop" message to the browser first.** The server's outgoing queue has an **urgent lane**, so this
   message overtakes any audio already waiting to be sent. The browser stops all sound when it arrives.
2. **Deletes the old answer's audio** that is still waiting on the server.
3. **Cancels the Gemini request and the Piper voice task.**
4. **Keeps listening.** The user's words are already being turned into text, and they become the next question.

**Old audio can never play:** every audio part carries the number of its answer. After an interruption, the browser
ignores any part from the old answer.

**Memory:** the cut answer is remembered as "interrupted". So when the user says "Stop. Give me only the short
answer.", Gemini knows which question to answer briefly.

**How the server knows if audio is still playing:** the browser reports when an answer starts and finishes playing.
So speaking after an answer has finished is just a new question, not an interruption.

### Tools used in this phase

| Tool | Why | How it relates to the assignment |
|---|---|---|
| Priority send queue (urgent lane) | The stop message must not wait behind audio | "Immediate audio playback cancellation" |
| asyncio task cancellation | Stops the Gemini stream and the voice task cleanly | "LLM task cancellation, TTS task cancellation" |
| Deleting queued audio | Nothing old is sent after the stop | "Audio buffer clearing" |
| Answer number on every audio part | The browser can drop late parts of an old answer | "Prevention of stale audio playback" |
| Conversation memory with "interrupted" mark | The next answer understands the interruption | "New conversation-turn processing" |

### Results (20 interruptions, real Gemini)

| Measurement | Median | Worst |
|---|---|---|
| **Speech confirmed → audio stopped** | **4.8 ms** | 6.1 ms |
| From the very start of the user's speech (includes the 160 ms check) | 165 ms | 166 ms |
| Gemini and the voice task cancelled on the server | 3.2 ms | 4.5 ms |
| Interruptions under 150 ms | **20 of 20** | |
| Old audio received after the stop | **0** | |

In the real browser test, the app showed *"stopped – interrupted by you in 3.0 ms"*.

### Problems found and fixed

* **"Stop. Give me only the short answer." got the reply "Got it."** This happened when the answer had finished
  being written but was still playing: the interruption was not saved in the memory. Now it is, and all 20 test
  interruptions got a correct short answer.

### The main risk: echo

With laptop speakers, the microphone can hear the assistant's own voice, and it may interrupt itself. Chrome's echo
cancellation removes most of this, but **headphones** solve it completely. Barge-in can be switched off with
`BARGE_IN=0` in `.env`.

---

## 8. How the work was tested and measured

### Automatic tests (58 in total)

| File | Tests | What they check |
|---|---|---|
| `tests/test_phase1.py` | 14 | message format, speech detection rules, the real VAD model, a full WebSocket run |
| `tests/test_phase2.py` | 15 | image comparison, keyframe choice, frame rate, visual memory, the Gemini worker |
| `tests/test_phase3.py` | 20 | text cutting, early start, transcript check, memory, real speech models, full WebSocket run |
| `tests/test_phase4.py` | 9 | urgent queue, interrupting while thinking and speaking, no mixed answers, full WebSocket run |

The tests use a **fake AI**, so they are free and never call Gemini.

### Benchmarks

| Script | What it does | Report |
|---|---|---|
| `tools/vision_benchmark.py` | Runs the synthetic test video 10 times | `reports/phase2_vision_benchmark.md` |
| `tools/turn_benchmark.py` | A "robot user" asks 25 spoken questions in real time | `reports/phase3_benchmark.md` |
| `tools/bargein_benchmark.py` | The robot interrupts 20 long answers | `reports/phase4_bargein_benchmark.md` |

**How delays are measured fairly:** the start and the end of each measurement are taken on the **same clock**. For
example, TTFAB = (time the first answer audio arrived) minus (time the audio piece that confirmed the end of the
question was recorded), both measured in the browser (or in the robot client).

---

## 9. Final results

| Requirement | Target | Result | Met? |
|---|---|---|---|
| Stream audio and video, detect speech | works reliably | 0 audio pieces lost, events in 1–5 ms | Yes |
| Filter camera frames, save tokens | send only useful frames | 95–98 % filtered, all real changes caught | Yes |
| Answer streamed out loud | streaming end to end | speaking starts before the answer is complete | Yes |
| TTFAB | under 500 ms | median 668 ms (5 of 25 under 500 ms) | **No** |
| Barge-in cancellation | under 150 ms | median 4.8 ms (20 of 20) | Yes |
| All 6 demo scenarios | work | tested with real Gemini and in Chrome | Yes |

---

## 10. Limitations and possible improvements

| Limitation | Reason | Possible improvement |
|---|---|---|
| TTFAB about 0.6–1.1 s instead of 0.5 s | Gemini needs about 0.5 s for its first word | Use a faster answer model, such as Groq or a small local model |
| "Rate limit reached" messages | The free Gemini key allows few requests | Fewer Gemini calls, or a paid key |
| May interrupt itself with speakers | The microphone hears the speakers | Use headphones |
| No answers about today's news | Gemini has no internet access here | Turn on Gemini's Google Search (slower) |
| Some words still misheard | Noise and unusual names | Speak clearly near the microphone |
| Only tested on macOS | No Windows/Linux machine available | Test on those systems |

---

## 11. Glossary

| Word | Meaning |
|---|---|
| **ASR** | Automatic Speech Recognition: turning speech into text |
| **TTS** | Text-To-Speech: turning text into spoken audio |
| **LLM** | Large Language Model: the AI that writes answers (Gemini) |
| **VLM** | Vision-Language Model: an AI that understands images and text |
| **VAD** | Voice Activity Detection: is someone speaking right now? |
| **TTFAB** | Time To First Audio Byte: from the end of the question to the first sound of the answer |
| **Barge-in** | Interrupting the assistant while it speaks |
| **WebSocket** | A connection that stays open so both sides can send data at any time |
| **Streaming** | Handling data piece by piece as it arrives |
| **Pipelining** | Several steps working at the same time on different pieces |
| **Keyframe** | A camera image chosen as important enough to send to the AI |
| **Token** | The unit AI models count and charge by |
| **Bounded queue** | A waiting line with a maximum length |
| **Hysteresis** | Using different limits to enter and leave a state, so it does not flicker |
| **Latency** | Delay; the time between cause and effect |
| **Median / p95** | The middle value / the value that 95 % of measurements are below |
| **Echo** | The assistant's own voice coming back into the microphone |
