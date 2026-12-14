# Phase 3 Benchmark: How Fast Does the Assistant Start Answering?

Measured on 2026-12-12 with `python tools/turn_benchmark.py`.
Computer: MacBook (Apple silicon, arm64), macOS, Python 3.14.

## What was tested

How long it takes from the end of a spoken question until the first sound of the answer arrives.
The assignment calls this **TTFAB** (Time To First Audio Byte). The target is **under 500 ms**.

## How it was tested

1. A test program (a "robot user") asked **25 spoken questions**, one after another, like a real conversation.
2. The questions were spoken by the Mac's text-to-speech voice and sent in real time, in 32 ms pieces, exactly like a microphone.
3. At the same time it sent camera images of a person holding a phone.
4. After each answer finished playing, it waited 2 s and asked the next question.
5. **TTFAB** = time the first answer audio arrived − time the question was confirmed finished (after 400 ms of silence).
   Both times are taken on the robot's own clock.

Models: answers `gemini-3.5-flash-lite`, speech-to-text Zipformer (this test ran before Parakeet was added),
voice `piper en_US-lessac-medium`.

## Results

| Measurement (ms) | Median | Average | 95 % | Best | Worst |
|---|---|---|---|---|---|
| **TTFAB** (first answer audio) | **668** | 660 | 869 | 406 | 908 |
| TTFAB counted from the real end of speech (+ the 400 ms wait) | 1052 | 1044 | 1253 | 790 | 1292 |

* Answers under 500 ms: **5 of 25**. **The 500 ms target is not met.**
* Questions understood word for word by speech-to-text: 17 of 25
* Answers that used the early start: 22 of 25
* The camera image was attached to 0 of 25 questions (the text memory was used instead)

## Where the time goes

Times after the question was confirmed finished. A negative time means the step was already done before.

| Step | Median (ms) | Average | 95 % | Best | Worst |
|---|---|---|---|---|---|
| Final text of the question ready | −129 | −112 | 34 | −176 | 46 |
| Gemini's first word | 512 | 522 | 795 | 240 | 811 |
| First piece of text ready to speak | 562 | 574 | 796 | 333 | 811 |
| First audio made by the voice (Piper) | 666 | 659 | 868 | 403 | 906 |
| First audio sent to the browser | 666 | 659 | 868 | 404 | 906 |

**In simple words:** the question text is ready before the question is even confirmed finished. Then Gemini needs
about **0.5 s** to send its first word. Turning that into speech adds about **0.15 s**. So Gemini is the slow step.

## Before and after the speed improvements

Two versions were run back to back on the same evening, 25 questions each, so Gemini's speed was similar.

| Version | Median | 95 % | Worst | Under 500 ms |
|---|---|---|---|---|
| Before (no second request, no "speak when Gemini pauses") | 625 ms | 1074 ms | 1709 ms | 20 % |
| After (both switched on) | 668 ms | **869 ms** | **908 ms** | 20 % |

* The **slow cases got much better** (worst case 1709 → 908 ms).
* The **median stayed about the same**, because it depends on Gemini's own speed, which changed by about
  ±100 ms between runs.

Earlier runs on the same day, when Gemini was busier, had medians of 946 ms and 1113 ms.

## Every question

| # | Question asked | What speech-to-text heard | TTFAB (ms) | Answer |
|---|---|---|---|---|
| 1 | What device am I holding? | What device am I holding? | 778 | You aren't holding a device; you're standing in front of a large vertical screen. |
| 2 | What is its purpose? | What is its purpose? | 406 | It displays information, acting like a giant digital sign or interactive board. |
| 3 | What can you see right now? | What can you see right now? | 648 | You're looking at a screen on a table. |
| 4 | What colour is it? | What color is it? | 782 | The screen is blue. |
| 5 | Is there anything else in the picture? | Is there anything else in the picture? | 706 | I see a textured wall behind the screen. |
| 6 | Can you describe the scene in detail? | Can you describe the scene in detail? | 491 | You're standing in front of a large blue screen mounted against a textured wall, and you're currently reaching out to to |
| 7 | Where am I? | Where am I? | 685 | You're indoors, standing right in front of a large screen against a textured wall. |
| 8 | What am I doing? | What am I doing? | 762 | You're touching the screen. |
| 9 | How many objects can you see? | How many objects can you see? | 823 | I see two main things: the screen and you. |
| 10 | Is the phone turned on? | Is the phone turned on? | 816 | I don't see a phone in the view, just the screen you're interacting with. |
| 11 | What was the first thing you saw? | What was the first thing you saw? | 466 | The first thing I saw was a large blue screen. |
| 12 | Tell me a fun fact about phones. | Tell me a fun fact about ferns | 673 | Ferns have been around for over three hundred million years, which is long before flowering plants or dinosaurs even exi |
| 13 | Give me a short answer. What am I holding? | Give me a short answer what am I holding | 584 | You're holding a smartphone. |
| 14 | What is behind me? | What is behind me? | 512 | There's a textured wall directly behind you. |
| 15 | Can you read any text? | Can you read any text? | 654 | I can't make out any text on your phone right now. |
| 16 | Is my hand visible? | Is my hand visible? | 869 | Yes, your hand is holding the phone. |
| 17 | What should I use this device for? | What should I use this device for? | 908 | You can use it for browsing the web, checking messages, or taking pictures. |
| 18 | Explain how a touchscreen works. | He explained how a dutch screen works | 712 | Did you mean a touch screen? |
| 19 | What is the main object? | What is the main object? | 668 | You're holding a smartphone. |
| 20 | Has anything changed? | Has anything changed? | 447 | Nothing's changed, you're still holding the phone. |
| 21 | Is it a laptop or a phone? | Is it a lap atop or a phone? | 422 | It's a smartphone. |
| 22 | What shape is it? | Warship is it | 614 | No, that's just your smartphone. |
| 23 | Summarise what you have seen so far. | Summarize what you have seen so far | 630 | You started near a large blue screen, and now you're holding a smartphone. |
| 24 | What would you call this object? | What would you call this object? | 843 | That's a smartphone. |
| 25 | Thank you, what did I ask first? | Thank you what did I ask first | 610 | You first asked what you should use that device for. |

## Notes

* The slowest step is Gemini sending its first word. Its speed changes during the day.
* The time until the answer is actually heard ("first sound") can only be measured in a browser.
  See `reports/benchmark_report.md` for the numbers measured in Chrome.
* Speech-to-text mistakes in this table come from the old model. It has since been replaced by Parakeet for the
  final text (word errors on Indian-English test voices: 15.3 % → about 6 %).
