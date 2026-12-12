# Phase 2 – Vision filter benchmark

Generated 2026-12-12 16:13 by `python tools/vision_benchmark.py --seeds 10 --fps 8`
on arm64 / Darwin 27.2.0, Python 3.14.6, OpenCV 5.1.0.

**Input:** synthetic 24 s webcam timeline (11 segments), rendered with 10
different noise seeds at 8 fps. It includes sensor noise, 1 px jitter, exposure drift, motion blur,
a ±15 % lighting flicker, a hand passing through, two object swaps, the lens being covered, a held phone with
tremor, and an empty desk. Ground truth: 4 real scene changes per run (initial view, bottle→laptop, laptop→phone,
phone→empty).

**Settings:** change thresholds pixel 0.1 / histogram 0.2,
settle 400 ms, max wait 2000 ms, analysis width 160 px.
Image-token estimate uses width×height/750 (410 tokens per 640×480 frame, 262 per keyframe at
512 px).

### A. Fixed capture rate (8 fps)

| Metric | Value |
|---|---|
| Frames produced by camera | 1920 |
| Frames sent to server & analysed | 1920 (100 %) |
| Keyframes (would go to the vision model) | 40 |
| Frames filtered out | 1880 (97.9 % of analysed) |
| Skip reasons | redundant 1332, motion 229, dark 160, settling 153, reverted 6 |
| Real scene changes | 40 |
| Recall (change → keyframe showing the new scene, ≤ 2.5 s) | 100.0 % |
| False keyframes | 0  |
| Keyframes caused by flicker / passing hand / covered lens | 0 |
| Clean keyframes (not mid-motion, not dark) | 40 / 40 |
| Detection delay (real change → keyframe), mean / p95 | 0.49 s / 0.62 s |
| Analysis time per frame p50 / p95 / max | 0.33 / 0.38 / 21.52 ms |
| Est. image tokens: every analysed frame vs keyframes only | 787,200 vs 10,480 (98.7 % less) |

### B. Dynamic sampling (browser follows the server's fps hints: 8 fps while changing, 4 normal, 2 when idle)

| Metric | Value |
|---|---|
| Frames produced by camera | 1920 |
| Frames sent to server & analysed | 1074 (56 %) |
| Keyframes (would go to the vision model) | 40 |
| Frames filtered out | 1034 (96.3 % of analysed) |
| Skip reasons | redundant 596, motion 220, settling 162, dark 50, reverted 6 |
| Real scene changes | 40 |
| Recall (change → keyframe showing the new scene, ≤ 2.5 s) | 100.0 % |
| False keyframes | 0  |
| Keyframes caused by flicker / passing hand / covered lens | 0 |
| Clean keyframes (not mid-motion, not dark) | 40 / 40 |
| Detection delay (real change → keyframe), mean / p95 | 0.55 s / 0.62 s |
| Analysis time per frame p50 / p95 / max | 0.34 / 0.38 / 0.51 ms |
| Est. image tokens: every analysed frame vs keyframes only | 440,340 vs 10,480 (97.6 % less) |


**Limitations.** Synthetic footage is cleaner than a real webcam: no real lighting, shadows or
compression artefacts. These numbers validate the filtering logic and give its cost. Real-webcam behaviour
is checked with the live UI (Phase 2 test steps in the README). Vision-model accuracy is measured separately
on real photos (`--vlm-images`), not on these drawings.
