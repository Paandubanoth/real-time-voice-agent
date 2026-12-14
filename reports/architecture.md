# Architecture

This document shows how the parts of the system are connected and how data moves between them.

---

## 1. The whole system

```
+-------------------- BROWSER (frontend/) --------------------+
|                                                              |
|   Microphone          Webcam             Chat page   Speaker |
|       |                  |                    ^         ^    |
|   AudioWorklet       Canvas                   |         |    |
|   16 kHz, 32 ms      JPEG, 2-8 per second     |      Player  |
|       |                  |                    |         |    |
+-------|------------------|--------------------|---------|----+
        |  audio           |  images     text + events  answer audio
        v                  v                    |         |
=================== ONE WEBSOCKET CONNECTION ===|=========|=====
        |                  |                    |         |
+-------|------------------|--------------------|---------|----+
|       v                  v                    |         |    |
|   Speech detection   Camera filter            |         |    |
|   (Silero VAD)       (OpenCV)                 |         |    |
|       |                  |                    |         |    |
|       v                  v                    |         |    |
|   Speech-to-text     Gemini describes  ---> Visual       |   |
|   (local)            keyframes              memory       |   |
|       |                                       |          |   |
|       +------------> question + memory + chat history    |   |
|                                  |                       |   |
|                                  v                       |   |
|                       Gemini writes the answer ----------+   |
|                       (streamed, piece by piece)         |   |
|                                  |                       |   |
|                                  v                       |   |
|                       Voice (Piper, local) --------------+   |
|                                                              |
+-------------------- SERVER (backend/, Python) ---------------+
```

* Everything between the browser and the server goes through **one WebSocket**.
* Gemini (in the cloud) is used twice: to describe camera images, and to write answers.
* Speech detection, speech-to-text and the voice run **on the user's computer**.
* The API key stays on the server. The browser never sees it.

---

## 2. Inside the server: one session per user

When a browser connects, the server creates a **Session**. Its parts run at the same time and pass data through
queues with a size limit, so one slow part never blocks another.

```
                     +---> audio queue (max 2 s) ----> speech detection ---> answer pipeline
                     |                                                             |
receive messages ----+---> image queue (max 2, newest wins) ---> camera filter    |
                     |                                               |             |
                     +---> control messages (start, stop, ...)       v             |
                                                              Gemini describe      |
                                                                     |             |
                                                                     v             v
                                                            +---------------------------+
                                                            |  SEND QUEUE               |
                                                            |   urgent lane  (stop)     |
                                                            |   normal lane  (answers)  |
                                                            |   low lane     (stats)    |
                                                            +-------------+-------------+
                                                                          |
                                                                          v
                                                                  send to the browser
```

---

## 3. Phase 1: speech detection

Every 32 ms of audio gets a speech score from 0 to 1. The score moves the system between two states:

```
              score above 0.5 for 160 ms
   SILENCE  ----------------------------->  SPEECH
      ^                                        |
      |      score below 0.35 for 400 ms       |
      +----------------------------------------+
```

* 160 ms to start: coughs and clicks are ignored.
* 400 ms to end: short pauses between words do not end the question.
* At 160 ms of silence, the answer is already prepared in the background (see section 5).

---

## 4. Phase 2: camera image filtering

```
new image
   |
   v
shrink to 160 px, grey, blur  (about 1.4 ms)
   |
   v
too dark? ---------------------------- yes --> skip
   | no
   v
different from the last keyframe? ---- no ---> skip
   | yes
   v
still for 0.4 s? --------------------- not yet --> wait (skip)
   | yes                                went back to the old view --> skip
   v
KEYFRAME (the sharpest still image)
   |
   v
Gemini describes it (in the background, about 1.5 s)
   |
   v
visual memory: current view, objects seen, recent changes
```

The server also tells the browser how many images to send: 8 per second while the scene changes, 2 per second
when nothing changes.

---

## 5. Phase 3: from a question to a spoken answer

```
time ---->

user speaks .......... | pause
                       |
                       +-- 160 ms silence: final text of the question (Parakeet, about 85 ms)
                       |                   Gemini starts writing the answer (held back)
                       |
                       +-- 400 ms silence: question confirmed finished
                       |                   held answer is released
                       |
                       +-- Gemini's first words arrive (about 0.5 s)
                       |      -> first sentence cut out
                       |      -> Piper turns it into audio (about 0.1 s)
                       |      -> sent to the browser in 200 ms pieces
                       |
                       +-- browser plays piece 1 while Gemini is still writing the rest
```

* If the user keeps talking after the 160 ms pause, the prepared answer is thrown away.
* The prepared answer is only used if the final text has the same words.
* Each step passes small pieces to the next step without waiting for the end. This is called **pipelining**.

---

## 6. Phase 4: interrupting the assistant

```
assistant is answering (thinking or speaking)
   |
user starts talking
   |
   v
speech confirmed (160 ms)
   |
   +--> 1. "stop" message on the urgent lane --> browser stops the sound (about 5 ms)
   +--> 2. delete the old answer's audio still waiting to be sent
   +--> 3. cancel Gemini and the voice
   +--> 4. remember the old answer as "interrupted"
   |
   v
the user's new words become the next question
```

Every audio piece carries the number of its answer, so the browser ignores any late piece from an interrupted answer.

---

## 7. Where each part lives

| Part | Files |
|---|---|
| Web page | `frontend/index.html`, `style.css`, `app.js`, `audio-processor.js` |
| Server start and settings | `backend/main.py`, `backend/config.py`, `run.py` |
| Connection and session | `backend/streaming/websocket_manager.py`, `protocol.py`, `outbox.py` |
| Phase 1 | `backend/ingestion/audio_stream.py`, `vad.py`, `video_stream.py` |
| Phase 2 | `backend/vision/frame_processor.py`, `vision_pipeline.py`, `describer.py`, `visual_buffer.py` |
| Phase 3 | `backend/intelligence/asr.py`, `llm.py`, `tts.py`, `context_manager.py`, `backend/streaming/pipeline.py` |
| Phase 4 | `backend/streaming/pipeline.py`, `backend/streaming/outbox.py`, `frontend/app.js` |
| Measurements | `backend/evaluation/`, `tools/`, `tests/` |
