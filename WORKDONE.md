# Work Done: Real-Time Multimodal Voice Agent

This document explains the project step by step: what was asked, how the system works, and what was done in each
phase.

**Contents**

1. [The problem statement](#1-the-problem-statement)
2. [How the whole system works](#2-how-the-whole-system-works)
3. [Tools used in the project](#3-tools-used-in-the-project)
4. [Phase 1: Streaming and speech detection](#4-phase-1-streaming-and-speech-detection)
5. [Phase 2: Camera filtering and visual memory](#5-phase-2-camera-filtering-and-visual-memory)
6. [Phase 3: Spoken answers](#6-phase-3-spoken-answers)
7. [Phase 4: Interrupting the assistant](#7-phase-4-interrupting-the-assistant)
8. [Testing](#8-testing)
9. [Final results](#9-final-results)
10. [Limitations](#10-limitations)
11. [Glossary](#11-glossary)

---

## 1. The problem statement

### 1.1 What we had to build

A voice assistant that runs in a web browser and can see, listen and speak.

1. It watches the user through the **webcam**.
2. It listens to the user through the **microphone**.
3. When the user asks a question, it **answers out loud**.
4. It uses **what it sees** and **what was said before** to answer.
5. It must be **fast**: the answer should start less than **500 ms** after the user stops speaking.
6. The user must be able to **interrupt** it, and it must stop in less than **150 ms**.

### 1.2 The four phases of the assignment

1. **Phase 1:** send live microphone audio and camera images to the server, and detect when the user starts and
   stops speaking.
2. **Phase 2:** do not send every camera image to the AI. Choose only the important ones, and keep a short memory of
   what was seen.
3. **Phase 3:** turn speech into text, get an answer from the AI, and speak it. Every step must stream, so the
   answer starts before it is complete. Target: under 500 ms.
4. **Phase 4:** if the user speaks while the assistant talks, stop everything in under 150 ms and answer the new
   question.

### 1.3 The six demo scenarios

1. Show a phone and ask "What device am I holding?"
2. Show a bottle, then a laptop, and ask what is visible now.
3. Ask "What object am I holding?", then "What is its purpose?"
4. Ask for a long answer; it must start speaking before the full answer is ready.
5. Interrupt a long answer with "Stop. Give me only the short answer."
6. Ask many questions and interrupt many times without restarting.

### 1.4 Rules

1. The server must be written in Python, with FastAPI, WebSockets and asyncio.
2. API keys must stay secret and never be in the browser code.
3. Queues must have a size limit, and errors must be handled.
4. Every delay must be measured with timestamps, and no numbers may be invented.
5. We must deliver: the code, a README, setup instructions, an architecture document, a benchmark report and a
   demo video.

---

## 2. How the whole system works

### 2.1 The two halves

1. **The browser** shows the chat page, uses the camera and microphone, and plays the answer.
2. **The server** is a Python program on the same computer. It does all the processing.
3. They are connected by **one WebSocket**, a connection that stays open so both sides can send data at any time.

### 2.2 The architecture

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

More detailed diagrams are in [reports/architecture.md](reports/architecture.md).

### 2.3 What happens when you ask a question

1. You press **Start**. The browser asks for camera and microphone permission and connects to the server.
2. Every 32 ms, a small piece of microphone audio is sent to the server.
3. A few times per second, a camera image is sent to the server.
4. The server keeps only camera images where something changed, and asks Gemini to describe them.
5. The descriptions are saved in a short text memory.
6. You start speaking. The server notices it and starts turning your speech into text.
7. You pause. After 160 ms of silence, the server starts preparing the answer, but does not send it yet.
8. After 400 ms of silence, your question is confirmed as finished, and the prepared answer is released.
9. Gemini's answer arrives in small pieces.
10. Each sentence is turned into speech and sent to the browser straight away.
11. The browser plays the first sentence while the rest is still being written.
12. If you start speaking while it talks, the assistant stops at once and listens to you.

---

## 3. Tools used in the project

| Tool | Where | What it does here |
|---|---|---|
| HTML, CSS, JavaScript | Browser | The chat page, camera and microphone access, audio playback |
| Web Audio API | Browser | Records the microphone in small pieces and plays the answer without gaps |
| WebSocket | Browser and server | One open connection for audio, images and answers |
| Python, FastAPI, uvicorn | Server | The web server |
| asyncio | Server | Lets the server do many things at the same time |
| NumPy | Server | Audio and images are handled as arrays of numbers |
| Silero VAD | Phase 1 | Decides if a piece of audio contains speech |
| OpenCV | Phase 2 | Compares camera images to find real changes |
| Google Gemini | Phases 2 and 3 | Describes images and writes the answers |
| sherpa-onnx (Zipformer, Parakeet) | Phase 3 | Speech-to-text on the user's computer |
| Piper | Phase 3 | Text-to-speech on the user's computer |
| pytest | Testing | Runs the 60 automatic tests |

**Why some tools run on the computer and not in the cloud:**

1. They are free and need no key.
2. They have no network delay.
3. We measured the cloud option and it was much slower. For example, sending audio to Gemini took about 30 seconds,
   while local speech-to-text takes about 85 ms.

---

## 4. Phase 1: Streaming and speech detection

### 4.1 What we had to do

1. Capture the webcam and the microphone continuously.
2. Send audio and video to the server over a WebSocket.
3. Process the audio in small pieces.
4. Detect when the user starts and stops speaking.

### 4.2 How it works, step by step

**In the browser:**

1. The page asks for camera and microphone permission with `getUserMedia()`.
2. An **AudioWorklet** (a small program on the browser's audio thread) converts the sound to 16,000 samples per
   second.
3. It cuts the sound into pieces of 512 samples. Each piece is **32 ms** of sound.
4. Each piece is sent to the server immediately.
5. Camera images are drawn on a hidden canvas and compressed to **JPEG**.
6. If the connection is busy, an image is skipped instead of waiting, because old images are useless.

**The message format:**

7. Every message with audio or an image starts with a small **13-byte header**.
8. The header says what it is (audio or image), its number in the sequence, and the time it was captured.
9. The capture time is used later to measure delays.

**On the server:**

10. Each browser connection gets its own **session**.
11. The session runs several tasks at the same time: receiving, audio processing, image processing and sending.
12. Audio goes into a queue that holds at most about 2 seconds of sound.
13. Images go into a queue that holds at most 2 images. A new image replaces the oldest one.
14. If a queue is full, the oldest item is dropped and counted, so delays cannot build up.

**Speech detection:**

15. Every 32 ms piece of audio is given a **speech score** from 0 to 1 by the Silero VAD model.
16. Speech **starts** when the score stays above 0.5 for 160 ms. This ignores coughs and clicks.
17. Speech **ends** when the score stays below 0.35 for 400 ms. This ignores short pauses between words.
18. The 300 ms of audio just before the start is kept, so the first word is not cut off.
19. The server sends "speech started" and "speech ended" messages to the browser.

### 4.3 Tools used in Phase 1

**AudioWorklet (browser)**
* What: a small program that runs on the browser's audio thread.
* Why: it never stutters, and it lets us send audio in exact 32 ms pieces.
* Assignment link: "process incoming audio in small chunks, avoid unnecessary buffering".

**WebSocket**
* What: a connection that stays open in both directions.
* Why: audio and images must flow all the time, and answers must come back.
* Assignment link: "stream audio to the backend through WebSocket".

**FastAPI and asyncio**
* What: the Python web server, and Python's way of running many tasks at once.
* Why: required by the assignment; audio, images and AI calls must not wait for each other.
* Assignment link: "reliable asynchronous communication".

**Silero VAD on ONNX Runtime**
* What: a small speech-detection model (2 MB).
* Why: accurate and fast (about 1 ms per piece). ONNX Runtime runs it without installing the large PyTorch library.
* Assignment link: "voice activity detection, speech start and end detection".

**Bounded queues**
* What: waiting lines with a maximum length.
* Why: if something gets slow, delays and memory cannot grow forever.
* Assignment link: "use bounded queues to prevent unlimited buffering".

### 4.4 How it was tested

1. 14 automatic tests check the message format, the speech rules, the real VAD model and a full connection.
2. A test program streamed a recorded voice file to the server and checked every event.
3. It was also checked by hand in Chrome.

### 4.5 Results

1. 286 of 286 audio pieces were received and processed. None were lost.
2. Speech detection takes about 1 ms per 32 ms piece.
3. Speech events reach the browser in 1 to 5 ms.
4. The end of speech is confirmed after 384 ms of silence, as designed.

### 4.6 Problems and fixes

1. **Audio pieces were lost in a burst test (72 of 255).** Running the VAD in a separate thread was slower than the
   model itself. It now runs directly, in small batches.
2. **Recording started as soon as the page opened.** A **Start** button was added.
3. **The server could stop during a session.** It now waits until no session is active.

---

## 5. Phase 2: Camera filtering and visual memory

### 5.1 What we had to do

1. Do not send every camera image to the AI.
2. Detect real scene changes and skip repeated, blurry and dark images.
3. Change how often images are captured, depending on what happens.
4. Get a description of the important images, and keep a short visual memory.
5. Use as few AI tokens as possible.

### 5.2 How it works, step by step

**Comparing images (about 1.4 ms per image):**

1. Each image is shrunk to 160 pixels wide, turned grey and slightly blurred to remove camera noise.
2. It is compared with the last chosen image, called the **keyframe**.
3. First comparison: what share of the pixels changed a lot. More than 10 % means the layout changed.
4. Second comparison: a **colour histogram** (how much of each colour there is). A big difference means new things
   appeared.
5. Overall brightness is removed first, so light flicker does not count as a change.

**Choosing keyframes:**

6. If the image looks the same as the keyframe, it is skipped.
7. If the image is very dark (lens covered), it is skipped.
8. If something changed, the system waits until the scene has been nearly still for 0.4 s (small hand shaking is allowed).
9. It then keeps the **sharpest** of the still images as the new keyframe.
10. If the scene goes back to how it was (a hand passed through), nothing is sent.
11. If things keep moving for 1.2 s, the sharpest image is kept anyway.

**Changing the capture speed:**

12. The server tells the browser how many images to send.
13. 8 per second while the scene changes, 4 normally, and 2 when nothing changes for 4 seconds.

**Describing with Gemini:**

14. Only keyframes are sent to Gemini, resized to 512 pixels.
15. Gemini replies in a fixed format: a summary, the objects, the main object, the activity and any visible text.
16. Only one Gemini request runs at a time. A newer keyframe replaces a waiting older one.
17. An older reply can never overwrite a newer one.

**Visual memory:**

18. The memory keeps the current scene, every object seen (with the time), and recent changes such as
    "appeared: laptop, disappeared: bottle".
19. It is turned into a few lines of text:

    ```
    CURRENT VIEW (checked 2s ago): A person holds a black smartphone at a table.
    Main object: phone
    Visible objects: phone, hand, table
    RECENT CHANGES: [12s ago] appeared: phone
    SEEN EARLIER: bottle (40s ago)
    ```

20. In Phase 3 this text is sent with the question. Text is much smaller and quicker than an image.
21. When the user starts speaking, the newest image is checked again, so the memory is up to date.

### 5.3 Tools used in Phase 2

**OpenCV**
* What: the standard library for image processing.
* Why: resizing and comparing images takes about 1 ms, so every image can be checked.
* Assignment link: "frame difference detection, image resizing".

**Pixel difference and colour histogram**
* What: two simple ways to measure how different two images are.
* Why: together they catch real changes and ignore noise and light flicker.
* Assignment link: "scene change detection, redundant frame filtering".

**Sharpness score (Laplacian)**
* What: a number that is high for sharp images and low for blurry ones.
* Why: the AI gets the clearest image, not one with motion blur.

**Dynamic frame rate**
* What: the server tells the browser to send more or fewer images.
* Why: fewer images when nothing happens saves network and processing time.
* Assignment link: "dynamic frame sampling".

**Gemini Vision with a fixed reply format**
* What: Gemini describes the image in a fixed structure (JSON).
* Why: the same structure every time is easy to store and compare.
* Assignment link: "visual context extraction".

**Visual memory as text**
* What: a short text summary of what was seen.
* Why: it is ready instantly when the user asks, and uses far fewer tokens than images.
* Assignment link: "token optimization".

### 5.4 How it was tested

1. To test the filter we needed to know the right answer, so we created a **24-second test video** in code.
2. It shows a bottle, a hand swapping it for a laptop, light flicker, a hand passing through, a phone, a covered
   lens and an empty desk. It has exactly **4 real scene changes**.
3. Camera noise and small shaking were added.
4. The video was run **10 times** with different random noise.
5. 15 automatic tests check the filter, the memory and the Gemini worker.
6. The real webcam was checked in Chrome.

### 5.5 Results

1. 40 of 40 real scene changes were caught.
2. 0 wrong keyframes (none from flicker, a passing hand or a covered lens).
3. 97.9 % of images were filtered out.
4. A keyframe was made about 0.55 s after a change, on average.
5. Image tokens fell from 787,200 to 10,480 (98.7 % less).
6. With the real webcam: 134 images, 7 keyframes, 94.8 % filtered.
7. Gemini needs about 1.5 s to describe an image. This happens in the background, so answers are not delayed.

### 5.6 Problems and fixes

1. **A scene card appeared in the chat for every change.** Now one card appears at the start, and later changes are
   mentioned with the next answer.
2. **"Now holding: person" appeared in the changes.** People, faces and hands are no longer counted as held objects.
3. **In Chrome, keyframes came slowly while holding a phone.** A hand-held phone always moves a little, so the scene
   never looked "still" and each keyframe waited 2 s. The stillness limit was relaxed and the maximum wait cut to
   1.2 s. The test video still gave 40 of 40 changes and 0 wrong keyframes.

---

## 6. Phase 3: Spoken answers

### 6.1 What we had to do

1. Turn the user's speech into text.
2. Combine the question with what the camera sees.
3. Get an answer from the AI, streamed piece by piece.
4. Turn the answer into speech, piece by piece.
5. Play the audio in the browser while the rest is still being made.
6. First audio within 500 ms after the user stops speaking.

### 6.2 How it works, step by step

**Speech to text:**

1. While the user speaks, the **Zipformer** model turns the audio into words. These are the live captions in the chat.
2. When the user pauses, the more accurate **Parakeet** model turns the whole question into text (about 85 ms).

**Building the question for the AI:**

3. The server collects the instructions for Gemini (for example: "answer in one or two short spoken sentences").
4. It adds the last 8 questions and answers, so words like "it" can be understood.
5. It adds the visual memory text from Phase 2.
6. It adds what changed in the camera view since the last question.
7. It adds the user's question.
8. A camera image is added only if the scene really changed and is not described yet, because an image adds about
   0.45 s.

**Getting the answer:**

9. Gemini sends the answer back in small pieces of text.
10. Each piece is shown in the chat as soon as it arrives.

**Turning text into speech:**

11. The text is cut into sentences. The first piece may end at a comma, so speaking starts sooner.
12. Each sentence goes into a queue.
13. The **Piper** voice turns each sentence into audio in about 40 to 100 ms.
14. The audio is sent to the browser in pieces of 200 ms.

**Playing the audio:**

15. The browser plays each audio piece right after the previous one, so there are no gaps.
16. The first piece plays while Gemini is still writing the rest of the answer.

### 6.3 Tricks to save time

1. **Early start:** after 160 ms of silence, the answer is already prepared and held back. If the user keeps talking,
   it is thrown away. If the question is confirmed finished at 400 ms, it is released at once. This saves about
   150 to 250 ms.
2. **Same-words check:** the prepared answer is only used if the final text has the same words, so the assistant
   never answers a question that changed.
3. **Text instead of images:** the visual memory was prepared earlier, so no image has to be sent at question time.
4. **Second request:** if Gemini sends nothing for 750 ms, the same request is sent again and the faster reply is used.
5. **Speak when Gemini pauses:** if Gemini stops after its first few words, those words are spoken instead of waiting.
6. **Echo guard:** if the microphone hears the assistant's own voice, it is not treated as a new question.

### 6.4 Tools used in Phase 3

**Zipformer (sherpa-onnx)**
* What: a streaming speech-to-text model that works while the user is still talking.
* Why: very fast and gives live captions.
* Assignment link: "speech recognition".

**Parakeet 0.6B (sherpa-onnx)**
* What: a more accurate speech-to-text model for the whole question.
* Why: it was the most accurate fast model in our test with Indian-English voices.
* Assignment link: "speech recognition".

**Gemini `gemini-3.5-flash-lite`**
* What: the AI that writes the answer.
* Why: it was the fastest Gemini model we measured, and it can stream its answer.
* Assignment link: "multimodal reasoning, streaming LLM generation".

**Text chunker**
* What: our own code that cuts the answer into sentences.
* Why: speaking can start after the first sentence instead of the full answer.
* Assignment link: "incremental text processing".

**Piper**
* What: a text-to-speech voice that runs on the computer.
* Why: fast (about 40 to 100 ms per sentence), free and needs no key.
* Assignment link: "streaming TTS".

**Web Audio API**
* What: the browser's audio system.
* Why: it can schedule audio pieces exactly one after another.
* Assignment link: "chunk-based audio playback".

### 6.5 How the tools were chosen (by measuring)

1. Sending the question to Gemini as **audio** took about 30 seconds, so it was not used.
2. Sending it as **text** took 0.4 to 1.2 seconds to the first word, so this was used.
3. Four Gemini models were compared. `3.5-flash-lite` was about twice as fast as the others.
4. Five speech-to-text models were compared on 42 questions spoken by Indian-English voices with noise.
   The old Zipformer got 15.3 % of the words wrong; Parakeet got about 6 % wrong.

### 6.6 How it was tested

1. 22 automatic tests check the text cutting, the early start, the same-words check, the memory, the real speech
   models and a full connection. They use a fake AI, so they cost nothing.
2. A test program asked **25 spoken questions** in real time and measured every step.
3. The app was used in Chrome and every answer's timing was saved.

### 6.7 Results

**Test program (25 questions):**

1. Median time to the first answer audio (TTFAB): **668 ms**.
2. Best: 406 ms. Worst: 908 ms.
3. 5 of 25 answers were under 500 ms.
4. The question text was ready before the question was even confirmed finished.
5. Gemini needed about 512 ms to send its first word.

**Real use in Chrome (35 answers):**

6. Median TTFAB: 1160 ms.
7. Median time until the answer was actually heard: 1439 ms.

**The 500 ms target was not met.** Gemini alone needs about 0.5 s for its first word, and more when it is busy. All
our own steps together take about 0.15 s. A faster AI model would be needed to reach 500 ms.

### 6.8 Problems and fixes

1. **The first words of questions were lost** with a small speech model. We compared three models and switched.
2. **The last syllable was cut** ("holding" became "hold"). The model needed more silence at the end; this was raised
   from 0.4 s to 0.8 s.
3. **The camera image was sent too often** (11 of 25 questions). Small head movements created extra keyframes. Now
   only real scene changes add the image (0 of 25).
4. **Real speech was recognised badly** in Chrome ("India vs Sri Lanka" became "India was says streama"). After
   comparing five models, Parakeet now makes the final text.
5. **Chrome used an old copy of the page** after an update. The server now tells the browser to check for new files.
6. **"I can't see anything in your hands"** while the user was holding a phone. The user lifted the phone and asked
   at once, so the visual memory was still behind. Now, if the camera view is changing (or the newest change is not
   described yet), the **live camera image** is sent with the question.
7. **The early start was thrown away because of tiny transcript differences** (for example "what am holding" and
   "what am I holding"). Now one small difference like this is allowed; any real change of words still restarts
   the answer.

---

## 7. Phase 4: Interrupting the assistant

### 7.1 What we had to do

1. Keep listening to the microphone while the assistant speaks.
2. Detect when the user starts speaking during the answer.
3. Stop the audio at once.
4. Cancel the AI and the voice.
5. Clear any audio still waiting to be sent.
6. Make sure no old audio plays later.
7. Answer the new question.
8. Do all of this in under 150 ms.

### 7.2 How it works, step by step

1. The microphone and speech detection never stop, even while the assistant talks.
2. The browser tells the server when an answer starts and stops playing.
3. The user starts speaking. After 160 ms the speech is confirmed (so a cough does not count).
4. The server checks: is an answer still being written or still playing?
5. If yes, the server first sends a **"stop" message** to the browser.
6. This message uses an **urgent lane** in the send queue, so it overtakes any audio already waiting.
7. The browser stops all sound as soon as the message arrives.
8. The server deletes the old answer's audio that has not been sent yet.
9. The server cancels the Gemini request and the voice task.
10. The old answer is saved in the memory as "interrupted".
11. The user's words are already being turned into text, and become the next question.
12. Every audio piece carries the number of its answer, so the browser ignores any late piece from the old answer.

**Example:** the user says "Stop. Give me only the short answer." Gemini sees in the memory that its last answer was
interrupted, and answers that question again in one sentence.

### 7.3 Tools used in Phase 4

**Send queue with an urgent lane**
* What: our own queue with a fast lane for important messages.
* Why: the stop message must never wait behind audio.
* Assignment link: "immediate audio playback cancellation".

**asyncio task cancellation**
* What: Python's way of stopping a running task.
* Why: it stops the Gemini request and the voice cleanly.
* Assignment link: "LLM task cancellation, TTS task cancellation".

**Deleting waiting audio**
* What: removing the old answer's audio from the send queue.
* Why: nothing old is sent after the stop.
* Assignment link: "audio buffer clearing".

**Answer numbers on audio pieces**
* What: each audio piece carries the number of the answer it belongs to.
* Why: the browser can drop late pieces from an interrupted answer.
* Assignment link: "prevention of stale audio playback".

**Conversation memory**
* What: the last 8 questions and answers, with the "interrupted" mark.
* Why: the next answer understands what was interrupted.
* Assignment link: "new conversation-turn processing".

### 7.4 How it was tested

1. 9 automatic tests check the urgent lane, interrupting while thinking and while speaking, 5 interruptions in a row,
   and a full connection.
2. A test program interrupted **20 long answers** with "Stop. Give me only the short answer."
3. It was also tested in Chrome.

### 7.5 Results

1. Median time until the audio stopped: **4.8 ms**. Worst: 6.1 ms.
2. **20 of 20** interruptions were under 150 ms.
3. **0** audio pieces from interrupted answers arrived after the stop.
4. Gemini and the voice were cancelled in about 3 ms.
5. All 20 "short answer" requests got a correct short answer.
6. In Chrome, the stop message arrived in 3 to 7 ms, and the sound was silent after 56 to 60 ms (including the
   speaker's own delay).

### 7.6 Problems and fixes

1. **"Stop. Give me only the short answer." got the reply "Got it."** This happened when the answer had finished
   being written but was still playing; the interruption was not saved. Now it is saved, and all 20 tests passed.

### 7.7 The main risk: echo

1. With laptop speakers, the microphone can hear the assistant's own voice.
2. The assistant may then interrupt itself.
3. Chrome's echo cancellation removes most of this.
4. **Headphones** solve it completely.
5. Interruptions can be switched off with `BARGE_IN=0` in `.env`.

---

## 8. Testing

### 8.1 Automatic tests (60 in total)

1. `tests/test_phase1.py`: 14 tests for streaming and speech detection.
2. `tests/test_phase2.py`: 15 tests for the camera filter and visual memory.
3. `tests/test_phase3.py`: 22 tests for speech-to-text, answers and voice.
4. `tests/test_phase4.py`: 9 tests for interruptions.

The tests use a fake AI, so they are free and never call Gemini. Run them with `.venv/bin/python -m pytest -q`.

### 8.2 Benchmark programs

1. `tools/vision_benchmark.py` runs the test video 10 times. Report: `reports/phase2_vision_benchmark.md`.
2. `tools/turn_benchmark.py` asks 25 spoken questions. Report: `reports/phase3_benchmark.md`.
3. `tools/bargein_benchmark.py` interrupts 20 long answers. Report: `reports/phase4_bargein_benchmark.md`.
4. All results together: `reports/benchmark_report.md`.

### 8.3 How delays are measured fairly

1. The start and the end of each measurement are taken on the **same clock**.
2. Example: TTFAB = time the first answer audio arrived − time the question was confirmed finished.
3. Both times are measured in the browser (or in the test program), so clock differences between computers do not
   matter.

---

## 9. Final results

| Requirement | Target | Result | Met? |
|---|---|---|---|
| Stream audio and video, detect speech | reliable | 0 audio pieces lost, events in 1–5 ms | Yes |
| Send only useful camera images | as few as possible | 95–98 % filtered, all real changes caught | Yes |
| Streamed spoken answers | start before the answer is complete | yes | Yes |
| TTFAB | under 500 ms | median 668 ms (test), 1160 ms (Chrome) | **No** |
| Interruption | under 150 ms | median 4.8 ms (test), 3–7 ms (Chrome) | Yes |
| Six demo scenarios | all work | tested in Chrome and with the test program | Yes |

---

## 10. Limitations

1. **The answer starts after about 0.7 to 1.2 s, not 0.5 s.** Gemini is the slow step. A faster AI model would be needed.
2. **The free Gemini key has a request limit.** When it is reached, the app says so; wait a minute and ask again.
3. **With speakers, the assistant may interrupt itself.** Use headphones.
4. **Gemini has no internet access here,** so it cannot answer questions about today's news or scores.
5. **Some words are still misheard** in noisy rooms or with unusual names.
6. **Only tested on macOS.** Windows and Linux use the same code but were not tried on a real machine.

---

## 11. Glossary

| Word | Meaning |
|---|---|
| ASR | Automatic Speech Recognition: turning speech into text |
| TTS | Text-To-Speech: turning text into spoken audio |
| LLM | Large Language Model: the AI that writes answers |
| VAD | Voice Activity Detection: is someone speaking right now? |
| TTFAB | Time To First Audio Byte: time from the end of the question to the first sound of the answer |
| Barge-in | Interrupting the assistant while it speaks |
| WebSocket | A connection that stays open so both sides can send data at any time |
| Streaming | Handling data piece by piece as it arrives |
| Pipelining | Several steps working at the same time on different pieces |
| Keyframe | A camera image chosen as important enough to send to the AI |
| Token | The unit AI models count and charge by |
| Bounded queue | A waiting line with a maximum length |
| Echo | The assistant's own voice coming back into the microphone |
| Median | The middle value when all measurements are sorted |
