# Phase 4 Benchmark: How Fast Does the Assistant Stop When Interrupted?

Measured on 2026-12-13 with `python tools/bargein_benchmark.py`.
Computer: MacBook (Apple silicon, arm64), macOS, Python 3.14.

## What was tested

When the user starts talking while the assistant is answering, the assistant must stop **within 150 ms**.

## How it was tested

1. A test program (a "robot user") asked a question that needs a long answer, for example "Tell me a long story about the history of mobile phones."
2. It waited until the answer audio arrived, and listened for 1.2 s.
3. Then it spoke over the answer: "Stop. Give me only the short answer."
4. It measured how long it took until the stop message arrived. At that moment the browser stops the sound.
5. It checked that no audio from the interrupted answer arrived after the stop (must be 0).
6. This was repeated **20 times** in one conversation.

**Stop time** = time the stop message arrived − time the interrupting speech was confirmed (both on the robot's clock).
Speech is confirmed after 160 ms, so that a cough or a click does not interrupt the assistant.

## Results

| Measurement (ms) | Median | Average | 95 % | Best | Worst |
|---|---|---|---|---|---|
| **Stop time** (speech confirmed → audio stopped) | **4.8** | 4.7 | 5.6 | 1.7 | 6.1 |
| From the very start of the user's speech (+ the 160 ms check) | 164.8 | 164.7 | 165.6 | 161.7 | 166.1 |
| Gemini and the voice task cancelled on the server | 3.2 | 3.1 | 4.0 | 1.3 | 4.5 |

* Interruptions under 150 ms: **20 of 20**. **The target is met.**
* Interruptions detected: 20 of 20
* Audio from an interrupted answer received after the stop: **0** (must be 0)
* All 20 "Stop. Give me only the short answer." requests got a short answer to the interrupted question.

## Every interruption

| # | Long question | Stop (ms) | Cancelled (ms) | Old audio after stop | Short answer after "Stop" |
|---|---|---|---|---|---|
| 1 | Tell me a long story about the history of mobile phones. | 5.2 | 3.2 | 0 | Mobile fauns are mythical woodland creatures that evolved into the modern smartphones we use today. |
| 2 | Explain in detail how a smartphone camera works. | 5.4 | 3.5 | 0 | Light passes through a tiny lens onto a sensor to capture the digital image. |
| 3 | Describe everything you can see in as much detail as possible. | 4.8 | 2.8 | 0 | It's a smartphone on a table with a hand nearby. |
| 4 | Give me a long list of the things people use phones for, and explain each one. | 5.5 | 3.6 | 0 | Phones are used for calling, texting, browsing, and taking photos. |
| 5 | Tell me a long story about the history of mobile phones. | 4.1 | 2.8 | 0 | Once upon a time, woodland spirits traded messages through trees, eventually becoming the smartphones we use t |
| 6 | Explain in detail how a smartphone camera works. | 4.9 | 3.1 | 0 | A tiny lens focuses light onto a digital sensor to capture the picture. |
| 7 | Describe everything you can see in as much detail as possible. | 4.8 | 2.8 | 0 | It's a smartphone on a table with a hand near it. |
| 8 | Give me a long list of the things people use phones for, and explain each one. | 5.6 | 4.5 | 0 | Funds are used for necessities like housing, food, and healthcare. |
| 9 | Tell me a long story about the history of mobile phones. | 4.6 | 3.1 | 0 | Once upon a time, forest spirits inspired inventors to create modern mobile phones. |
| 10 | Explain in detail how a smartphone camera works. | 4.5 | 3.1 | 0 | Light passes through the lens onto a sensor to take the photo. |
| 11 | Describe everything you can see in as much detail as possible. | 4.4 | 2.9 | 0 | A person is using a smartphone on a table with a painting on the wall behind them. |
| 12 | Give me a long list of the things people use phones for, and explain each one. | 5.3 | 3.2 | 0 | People use funds for housing, food, and healthcare. |
| 13 | Tell me a long story about the history of mobile phones. | 5.3 | 3.2 | 0 | Forest spirits inspired modern phones. |
| 14 | Explain in detail how a smartphone camera works. | 4.4 | 3.2 | 0 | Light hits the sensor through a lens to take a picture. |
| 15 | Describe everything you can see in as much detail as possible. | 5.4 | 3.7 | 0 | It's a smartphone on a table. |
| 16 | Give me a long list of the things people use phones for, and explain each one. | 2.4 | 1.7 | 0 | Housing provides shelter, food nourishes the body, and healthcare ensures wellness. |
| 17 | Tell me a long story about the history of mobile phones. | 5.4 | 3.3 | 0 | Forest spirits inspired mobile phones. |
| 18 | Explain in detail how a smartphone camera works. | 6.1 | 4.0 | 0 | Light hits the sensor through a lens to take a picture. |
| 19 | Describe everything you can see in as much detail as possible. | 1.7 | 1.3 | 0 | A hand holding a smartphone. |
| 20 | Give me a long list of the things people use phones for, and explain each one. | 4.7 | 3.1 | 0 | Housing, food, and transport. |

Some answers mention "fauns" or "funds": the robot's voice said "phones", and the old speech-to-text model misheard
it. The final text now comes from a more accurate model.

## Notes

* Client and server ran on the same computer. Over Wi-Fi, add a few milliseconds of network time.
* In a browser, the sound also needs the speaker's own delay (about 50 ms on a Mac) to go silent.
  See `reports/benchmark_report.md` for the numbers measured in Chrome.
