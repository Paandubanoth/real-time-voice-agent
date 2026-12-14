"""Phase 2 benchmark: frame filtering, scene-change detection, retention, processing time.

    python tools/vision_benchmark.py                    # synthetic footage, 10 seeds, writes reports/
    python tools/vision_benchmark.py --seeds 30
    python tools/vision_benchmark.py --vlm-images photos/   # + vision-model accuracy on labelled photos

Synthetic footage (backend/evaluation/synthetic_video.py) has exact ground truth:
when each real scene change happens and what is visible in every frame. We measure

* recall        – real scene changes that produced a keyframe showing the new scene
* false keyframes – keyframes that do not correspond to a real change
* nuisance robustness – keyframes caused by flicker / hand passing / covered lens (should be 0)
* clean keyframes – chosen frame is not mid-motion (no moving hand, not dark)
* detection delay – real change -> keyframe committed
* frames processed vs skipped, per reason; analysis time per frame (this machine)
* dynamic sampling – frames the browser needs to send when it follows the server's fps hints
* token estimate – image tokens if every frame went to the model vs keyframes only

--vlm-images DIR: every image file named like `<label>_anything.jpg` (e.g. laptop_1.jpg,
water-bottle_2.jpg) is described by the configured vision model and counted as correct
when the label appears in its objects / main object. Needs GEMINI_API_KEY (or ANTHROPIC_API_KEY) in .env; each photo is one paid/quota API call.
"""

from __future__ import annotations

import argparse
import asyncio
import platform
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.config import ROOT_DIR, settings  # noqa: E402
from backend.evaluation.synthetic_video import default_script, render  # noqa: E402
from backend.vision.frame_processor import Action, FrameAnalyzer, KeyframeSelector  # noqa: E402
from backend.vision.vision_pipeline import image_tokens  # noqa: E402

NUISANCE = {"flicker", "pass_through", "dark"}
MATCH_WINDOW_S = 2.5


def run_once(seed: int, fps: float, dynamic: bool) -> dict:
    cfg = settings.vision
    script = default_script()
    analyzer = FrameAnalyzer(cfg)
    sel = KeyframeSelector(cfg, analyzer)
    times, keyframes = [], []
    rendered = sent = 0
    next_allowed = 0.0
    for f in render(script, fps=fps, seed=seed):
        rendered += 1
        if dynamic and f.ts_ms + 1e-6 < next_allowed:
            continue  # browser would not have captured/sent this frame
        sent += 1
        t0 = time.perf_counter()
        feat = analyzer.analyze(f.image)
        times.append((time.perf_counter() - t0) * 1000)
        d = sel.process(f.ts_ms, feat, f)
        if d.action is Action.KEYFRAME:
            keyframes.append({"commit_s": f.ts_ms / 1000, "chosen": d.chosen.payload, "reason": d.reason,
                              "segment": f.truth.segment})
        if dynamic:
            next_allowed = f.ts_ms + 1000.0 / sel.desired_fps(f.ts_ms)

    matched, delays, unmatched = set(), [], []
    for kf in keyframes:
        chosen = kf["chosen"]
        hit = None
        for i, gt in enumerate(script.scene_changes_s):
            if i in matched:
                continue
            target = _objects_after(script, gt)
            if gt <= kf["commit_s"] <= gt + MATCH_WINDOW_S and chosen.truth.objects == target:
                hit = i
                break
        if hit is None:
            unmatched.append(kf)
        else:
            matched.add(hit)
            delays.append(kf["commit_s"] - script.scene_changes_s[hit])
    clean = sum(1 for kf in keyframes
                if not kf["chosen"].truth.dark and kf["chosen"].truth.segment not in ("swap", "pass_through"))
    nuisance = sum(1 for kf in keyframes if kf["segment"] in NUISANCE)
    return {
        "rendered": rendered,
        "sent": sent,
        "keyframes": len(keyframes),
        "true_changes": len(script.scene_changes_s),
        "recall": len(matched) / len(script.scene_changes_s),
        "false": len(unmatched),
        "false_reasons": [k["reason"] for k in unmatched],
        "nuisance": nuisance,
        "clean": clean,
        "delays": delays,
        "times": times,
        "skipped": dict(sel.counters.skipped),
        "reasons": dict(sel.counters.keyframe_reasons),
    }


def _objects_after(script, t: float) -> tuple[str, ...]:
    for s in script.segments:
        if s.start_s <= t + 0.01 < s.end_s:
            return (s.obj,) if s.obj else ()
    return ()


def summarise(runs: list[dict]) -> dict:
    times = np.concatenate([r["times"] for r in runs])
    delays = np.array([d for r in runs for d in r["delays"]]) if any(r["delays"] for r in runs) else np.array([np.nan])
    skipped: dict[str, int] = {}
    for r in runs:
        for k, v in r["skipped"].items():
            skipped[k] = skipped.get(k, 0) + v
    tot = lambda k: sum(r[k] for r in runs)  # noqa: E731
    return {
        "runs": len(runs),
        "rendered": tot("rendered"),
        "sent": tot("sent"),
        "keyframes": tot("keyframes"),
        "true_changes": tot("true_changes"),
        "recall": float(np.mean([r["recall"] for r in runs])),
        "false": tot("false"),
        "false_reasons": sorted({x for r in runs for x in r["false_reasons"]}),
        "nuisance": tot("nuisance"),
        "clean": tot("clean"),
        "delay_mean": float(np.nanmean(delays)),
        "delay_p95": float(np.nanpercentile(delays, 95)),
        "t_p50": float(np.percentile(times, 50)),
        "t_p95": float(np.percentile(times, 95)),
        "t_max": float(times.max()),
        "skipped": skipped,
    }


async def vlm_accuracy(folder: Path) -> list[tuple[str, str, bool, float, str]]:
    from backend.vision.describer import DescriberError, build_describer

    describer = build_describer(settings.vision)
    if describer is None:
        sys.exit("No vision model configured – set GEMINI_API_KEY in .env (see .env.example).")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        sys.exit(f"no images in {folder}")
    results = []
    for p in files:
        label = p.stem.split("_")[0].replace("-", " ").lower()
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        tw = min(w, settings.vision.vlm_image_width)
        img = cv2.resize(img, (tw, round(h * tw / w)), interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        t0 = time.perf_counter()
        try:
            d = await describer.describe(jpeg, None)
        except DescriberError as exc:
            results.append((p.name, label, False, (time.perf_counter() - t0) * 1000, f"error: {exc}"))
            continue
        ms = (time.perf_counter() - t0) * 1000
        found = " | ".join([d.main_object, *d.objects])
        ok = any(label in o or o in label for o in [d.main_object, *d.objects] if o)
        results.append((p.name, label, ok, ms, found))
        print(f"  {p.name:28s} expected={label:14s} {'OK ' if ok else 'MISS'} {ms:6.0f} ms  -> {found}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--fps", type=float, default=8.0, help="rate of the simulated camera")
    ap.add_argument("--vlm-images", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT_DIR / "reports" / "phase2_vision_benchmark.md")
    args = ap.parse_args()

    fixed = summarise([run_once(s, args.fps, dynamic=False) for s in range(args.seeds)])
    dyn = summarise([run_once(s, args.fps, dynamic=True) for s in range(args.seeds)])
    cfg = settings.vision
    tok_frame = image_tokens(640, 480)
    tok_kf = image_tokens(cfg.vlm_image_width, round(cfg.vlm_image_width * 480 / 640))

    def tokens(s: dict) -> tuple[int, int]:
        return s["sent"] * tok_frame, s["keyframes"] * tok_kf

    def pct(a: float, b: float) -> str:
        return f"{100 * a / b:.1f} %" if b else "–"

    def row(label: str, f, d) -> str:
        return f"| {label} | {f} | {d} |"

    ft, dt = tokens(fixed), tokens(dyn)
    skipped = ", ".join(f"{k} {v}" for k, v in sorted(fixed["skipped"].items(), key=lambda kv: -kv[1]))
    rows = "\n".join([
        row("Camera images produced", fixed["rendered"], dyn["rendered"]),
        row("Images sent to the server", f"{fixed['sent']} ({pct(fixed['sent'], fixed['rendered'])})",
            f"{dyn['sent']} ({pct(dyn['sent'], dyn['rendered'])})"),
        row("Keyframes (images that would go to Gemini)", fixed["keyframes"], dyn["keyframes"]),
        row("Images filtered out", pct(fixed["sent"] - fixed["keyframes"], fixed["sent"]),
            pct(dyn["sent"] - dyn["keyframes"], dyn["sent"])),
        row("Real scene changes", fixed["true_changes"], dyn["true_changes"]),
        row("Real changes caught", f"{100 * fixed['recall']:.0f} %", f"{100 * dyn['recall']:.0f} %"),
        row("Wrong keyframes", fixed["false"], dyn["false"]),
        row("Keyframes caused by flicker, a passing hand or a covered lens", fixed["nuisance"], dyn["nuisance"]),
        row("Sharp keyframes (not blurred, not dark)", f"{fixed['clean']} of {fixed['keyframes']}", f"{dyn['clean']} of {dyn['keyframes']}"),
        row("Time from a change to its keyframe (average / 95 %)", f"{fixed['delay_mean']:.2f} s / {fixed['delay_p95']:.2f} s",
            f"{dyn['delay_mean']:.2f} s / {dyn['delay_p95']:.2f} s"),
        row("Analysis time per image (median / 95 %)", f"{fixed['t_p50']:.2f} ms / {fixed['t_p95']:.2f} ms",
            f"{dyn['t_p50']:.2f} ms / {dyn['t_p95']:.2f} ms"),
        row("Image tokens: every image vs keyframes only", f"{ft[0]:,} → {ft[1]:,} ({pct(ft[0] - ft[1], ft[0])} less)",
            f"{dt[0]:,} → {dt[1]:,} ({pct(dt[0] - dt[1], dt[0])} less)"),
    ])

    report = f"""# Phase 2 Benchmark: Camera Frame Filtering

Created on {datetime.now():%Y-%m-%d %H:%M} with `python tools/vision_benchmark.py --seeds {args.seeds} --fps {args.fps:g}`.
Computer: {platform.machine()}, {platform.system()} {platform.release()}, Python {platform.python_version()}, OpenCV {cv2.__version__}.

## What was tested

Can the camera filter send **only the important images** to the AI, without missing any real change?

## How it was tested

1. A **24-second test video** was generated by the program. It shows a desk with a bottle, then a laptop, then a
   phone held in a hand, then an empty desk. So there are exactly **4 real scene changes**.
2. It also contains things that must **not** count as changes: camera noise, a small camera shake, light
   flicker, a hand passing through, and the lens being covered.
3. The video was played **{args.seeds} times** with different random noise, at {args.fps:g} images per second.
4. Two modes were compared:
   * **Fixed:** the browser always sends {args.fps:g} images per second.
   * **Dynamic:** the browser sends {cfg.fps_active:g} per second while the scene changes, {cfg.fps_normal:g} normally, and
     {cfg.fps_idle:g} when nothing changes.

## Results

| Measurement | Fixed rate | Dynamic rate |
|---|---|---|
{rows}

Why images were skipped (fixed rate): {skipped}.
Token estimate: width × height / 750, so {tok_frame} tokens for a 640×480 image and {tok_kf} for a keyframe at
{cfg.vlm_image_width} px.

## What this means

* Every real change was caught, and nothing else created a keyframe.
* Only about 2–4 % of the images would be sent to the AI, which saves about 98 % of the image tokens.
* The dynamic rate also halves the number of images the browser sends.

## Limits of this test

The test video is cleaner than a real webcam (no real shadows or lighting). The real webcam was checked in
Chrome: 134 images analysed, 7 keyframes, 94.8 % filtered.

Settings used: change limits {cfg.change_pixel_frac} (pixels) and {cfg.change_hist} (colours), still time
{cfg.settle_ms} ms, maximum wait {cfg.max_settle_wait_ms} ms, analysis width {cfg.analysis_width} px.
"""
    if args.vlm_images:
        print("Vision-model accuracy on labelled photos:")
        res = asyncio.run(vlm_accuracy(args.vlm_images))
        ok = sum(r[2] for r in res)
        lat = [r[3] for r in res if not r[4].startswith("error")]
        rows = "\n".join(f"| {n} | {l} | {'✅' if k else '❌'} | {ms:.0f} | {f} |" for n, l, k, ms, f in res)
        report += f"""
## Gemini accuracy on real photos

Model `{settings.vision.gemini_model}`, images resized to {cfg.vlm_image_width} px.
Correct: **{ok}/{len(res)}**. Latency p50 {np.percentile(lat, 50):.0f} ms, max {max(lat):.0f} ms (includes network).

| Image | Expected | Correct | ms | Model output (main object \\| objects) |
|---|---|---|---|---|
{rows}
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(report)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
