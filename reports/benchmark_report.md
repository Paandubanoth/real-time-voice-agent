# Benchmark Report

This report collects every measurement made for the project in one place.
All numbers are measured; none are estimated. The detailed tables are in the phase reports:

* [phase2_vision_benchmark.md](phase2_vision_benchmark.md): camera frame filtering
* [phase3_benchmark.md](phase3_benchmark.md): answer speed (TTFAB)
* [phase4_bargein_benchmark.md](phase4_bargein_benchmark.md): interruptions (barge-in)

---

## 1. Summary

| Requirement | Target | Result | Met? |
|---|---|---|---|
| Audio streamed without loss | no lost audio | 0 of 286 audio pieces lost | Yes |
| Speech start/end detected quickly | fast and reliable | events reach the browser in 1–5 ms | Yes |
| Only useful camera images sent to the AI | as few as possible | 95–98 % of images filtered, 40 of 40 real changes caught | Yes |
| Answer starts quickly (TTFAB) | under 500 ms | median 668 ms (test program), 1160 ms (Chrome) | **No** |
| Interruption stops the assistant | under 150 ms | median 4.8 ms (test program), 3–7 ms (Chrome) | Yes |

---

## 2. Test conditions

* Computer: MacBook with Apple silicon (arm64), macOS, Python 3.14.
* The browser (or the test program) and the server ran on the same computer.
* AI model: Google Gemini `gemini-3.5-flash-lite`, reached over the internet with a free API key.
* Speech-to-text and the voice run locally on the computer.

Two kinds of tests were used:

| Kind | What it is | Good for |
|---|---|---|
| **Test program ("robot user")** | A script that speaks questions in real time, like a microphone, and measures everything | Many repeatable runs (20–25 each) |
| **Real use in Chrome** | The app used normally with a real voice and webcam; every answer's timing is saved | Real conditions, including when the sound is actually heard |

---

## 3. Phase 1: streaming and speech detection

| Measurement | Result |
|---|---|
| Audio pieces sent / processed / lost | 286 / 286 / 0 |
| Speech detection time per 32 ms audio piece | about 1 ms |
| Time for a speech event to reach the browser | 1–5 ms |
| Silence needed to confirm the end of a question | 384 ms (set to 400 ms) |

---

## 4. Phase 2: camera frame filtering

Test video: 24 seconds, played 10 times with different noise, 4 real scene changes each time.

| Measurement | Result |
|---|---|
| Real scene changes caught | 40 of 40 |
| Wrong keyframes (from flicker, a passing hand, a covered lens) | 0 |
| Images filtered out | 97.9 % |
| Time from a change to its keyframe | 0.55 s on average (never more than 1.2 s) |
| Analysis time per image | 0.33 ms |
| Image tokens: every image vs keyframes only | 787,200 → 10,480 (98.7 % less) |
| Images sent by the browser with the dynamic frame rate | 55 % of the fixed rate |

Real webcam in Chrome: 134 images analysed, 7 keyframes (94.8 % filtered), Gemini description about 1.5 s
(in the background, so it does not delay answers).

---

## 5. Phase 3: answer speed (TTFAB)

**TTFAB** = time the first answer audio arrives − time the question was confirmed finished.

### 5.1 Test program: 25 spoken questions

| Measurement (ms) | Median | Average | 95 % | Best | Worst |
|---|---|---|---|---|---|
| **TTFAB** | **668** | 660 | 869 | 406 | 908 |
| Question text ready (negative = before the question was confirmed) | −129 | −112 | 34 | −176 | 46 |
| Gemini's first word | 512 | 522 | 795 | 240 | 811 |
| First audio made by the voice | 666 | 659 | 868 | 403 | 906 |

Answers under 500 ms: **5 of 25**.

### 5.2 Real use in Chrome: 35 answers

These were measured in the browser while using the app normally on 12–13 December.

| Measurement (ms) | Median | Average | 95 % | Best | Worst |
|---|---|---|---|---|---|
| **TTFAB** (first answer audio arrived) | **1160** | 1241 | 2257 | 416 | 2466 |
| **First sound heard** (includes the speaker's delay) | **1439** | 1398 | 2315 | 510 | 2524 |
| First sound heard, counted from the moment the user stopped talking | 1823 | 1782 | 2699 | 894 | 2908 |
| Speaker output delay (reported by the browser) | 53 | 52 | 53 | 47 | 53 |

Why Chrome was slower than the test program:

* With a real person moving in front of the camera, the camera image had to be sent with the question more often
  (15 of 35 answers), and an image adds about 0.45 s.
* Many of these answers were given while Gemini was busy or near its free-key limit.
* 29 of the 35 answers were recorded before the new speech-to-text model was added, and 13 before the speed
  improvements.

### 5.3 Where the time goes

```
question confirmed finished
   |  question text: already ready (done during the pause)
   |  Gemini thinks .............................. about 500 ms   <-- the slow step
   |  first sentence cut out ..................... about 50 ms
   |  voice (Piper) makes the audio .............. about 100 ms
   v
first answer audio sent (about 650 ms)  -> plus about 53 ms for the speaker
```

Everything except Gemini takes about 150 ms. **The 500 ms target is not met** because Gemini alone needs about
500 ms, and up to 1 s or more when it is busy.

### 5.4 Choosing the tools by measuring

| Test | Result | Decision |
|---|---|---|
| Question sent to Gemini as audio | about 30 s | not used |
| Question sent to Gemini as text | 0.4–1.2 s to the first word | used |
| Four Gemini models compared (median time to first word) | 3.5-flash-lite 543 ms, 3.1-flash-lite 1085 ms, 3.6-flash 1259 ms | 3.5-flash-lite |
| Camera image added to the question | about +450 ms | only when the scene really changed |
| Shorter instructions for Gemini | no difference (543 vs 581 ms) | kept the full instructions |
| Five speech-to-text models on Indian-English test voices (word errors) | Zipformer 15.3 %, Whisper base 6.1 %, Whisper small 5.4 % (too slow), Moonshine 6.8 %, Parakeet 5.8 % | Parakeet for the final text |

### 5.5 Before and after the speed improvements (test program, 25 questions each)

| Version | Median | 95 % | Worst |
|---|---|---|---|
| Before | 625 ms | 1074 ms | 1709 ms |
| After (second request if Gemini is slow, speak when Gemini pauses) | 668 ms | 869 ms | 908 ms |

The slow cases improved a lot. The median did not change, because it depends on Gemini's speed at the time.

---

## 6. Phase 4: interruptions (barge-in)

**Stop time** = time the assistant's audio stopped − time the user's interrupting speech was confirmed.

### 6.1 Test program: 20 interruptions

| Measurement (ms) | Median | Average | 95 % | Best | Worst |
|---|---|---|---|---|---|
| **Stop time** | **4.8** | 4.7 | 5.6 | 1.7 | 6.1 |
| From the very start of the user's speech (+ 160 ms check) | 164.8 | 164.7 | 165.6 | 161.7 | 166.1 |
| Gemini and the voice cancelled on the server | 3.2 | 3.1 | 4.0 | 1.3 | 4.5 |

* Under 150 ms: **20 of 20**
* Audio from the interrupted answer arriving after the stop: **0**
* "Stop. Give me only the short answer." answered correctly: 20 of 20

### 6.2 Real use in Chrome: 3 interruptions

| Interruption | Stop message arrived | Sound silent (incl. speaker delay) | Gemini cancelled |
|---|---|---|---|
| 1 | 7 ms | 60 ms | 4.9 ms |
| 2 | 4 ms | 57 ms | 4.0 ms |
| 3 | 3 ms | 56 ms | 3.0 ms |

All well under 150 ms. (Earlier Chrome interruptions on 13 December were not timed in the browser, because the
browser was still using an old cached version of the page.)

---

## 7. Speech-to-text accuracy

42 test questions spoken by the Mac's Indian-English voices (Aman, Rishi, Tara), with background noise added.

| Model | Words wrong | Questions exactly right | Time per question |
|---|---|---|---|
| Zipformer (used at first) | 15.3 % | 25 of 42 | 90 ms |
| Whisper base | 6.1 % | 33 of 42 | 134 ms |
| Whisper small | 5.4 % | 33 of 42 | 426 ms |
| Moonshine base | 6.8 % | 33 of 42 | 53 ms |
| **Parakeet 0.6B (now used)** | **5.8 %** | **33 of 42** | **97 ms** |

Harder test (faster speech, echo and more noise, 36 questions): Parakeet 7.0 %, Whisper base 8.1 %,
Moonshine 11.6 %.

---

## 8. Honest conclusions

1. Phases 1, 2 and 4 meet their goals with a large margin.
2. Phase 3 works as a full streaming pipeline, but **TTFAB is above 500 ms**: about 0.67 s with the test program
   and about 1.2 s in real use. The cause is the cloud AI's time to its first word, not the rest of the system.
3. To reach 500 ms, the answer step would need a faster AI model (for example a faster cloud service or a small
   local model).
4. The test program numbers come from one computer, on one day, with a free API key. Real use over Wi-Fi or with a
   busy AI service will be slower.
