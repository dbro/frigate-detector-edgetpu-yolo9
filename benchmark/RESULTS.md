# v2.2 Benchmarks on Frigate-Style Surveillance Crops (2026-11)

These results compare the **v2.2** YOLOv9 model family (Coral EdgeTPU + 320×320 and 640×640 ONNX) against Frigate+ models, Frigate's default MobileDet, and earlier releases from this repository. Every model was scored with the same Frigate 0.18 pre- and post-processing (`min_score` 0.001 for AP, NMS IoU 0.4) and the same scorer.

## Headline Results: Surveillance Accuracy & Matched-FP Recall

| Model | Format | Time (ms) | VIRAT wAP | RainSnow | RS-gray | NIR / Stat FP @ 0.6 | `R@1%FP` (`@ thr`) | Tester FP Clips @ 0.7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **v2.2 yolov9c** | 640 ONNX | 149.1 | **66.25** | 40.93 | 38.58 | 0.7% / 0.8% | 38.7% (`@0.43`) | **0/15** |
| **v2.2 yolov9m** | 640 ONNX | 121.0 | 62.40 | 33.96 | 40.17 | 0.7% / 1.0% | 38.1% (`@0.40`) | **0/15** |
| **v2.2 yolov9s** | 640 ONNX | 38.9 | 60.36 | 34.27 | 27.85 | 0.3% / **0.0%** | 34.3% (`@0.40`) | **0/15** |
| **v2.2 yolov9c** | 320 ONNX | 42.2 | 64.34 | 41.72 | 37.59 | 0.3% / 1.0% | **40.2%** (`@0.40`) | **0/15** |
| **v2.2 yolov9m** | 320 ONNX | 41.2 | 62.83 | **43.48** | **42.72** | 0.3% / 0.8% | 38.1% (`@0.40`) | 1/15 |
| **v2.2 yolov9s** | 320 ONNX | 12.9 | 62.86 | 33.77 | 32.90 | **0.0%** / 0.8% | 34.0% (`@0.40`) | **0/15** |
| **v2.2 yolov9t** | 320 ONNX | **6.3** | 57.04 | 26.72 | 22.72 | **0.0%** / 0.5% | 31.0% (`@0.40`) | **0/15** |
| **v2.2 yolov9s slim** | 320 int8 (Coral) | **6.25** | 63.36 | 39.79 | 35.21 | **0.0%** / 0.5% | 30.4% (`@0.47`) | 3/15 |
| Frigate+ yolov9c | 640 ONNX | 150.6 | 55.79 | 29.99 | 38.81 | 0.3% / 5.8% | 23.1% (`@0.80`) | 0/15 |
| Frigate+ yolov9c | 320 ONNX | 42.3 | 57.73 | 33.01 | 30.88 | 0.7% / 4.0% | 24.0% (`@0.77`) | 0/15 |
| Frigate+ yolov9m | 640 ONNX | 122.2 | 52.56 | 25.68 | 31.26 | 0.0% / 6.0% | 24.0% (`@0.74`) | 0/15 |
| Frigate+ yolov9m | 320 ONNX | 35.7 | 56.07 | 27.91 | 29.07 | 0.0% / 5.8% | 25.6% (`@0.69`) | 0/15 |
| Frigate+ yolov9s | 640 ONNX | 46.0 | 53.72 | 25.80 | 25.84 | 0.0% / 7.0% | 8.0% (`@0.88`) | 0/15 |
| Frigate+ yolov9s | 320 ONNX | 15.4 | 54.56 | 28.04 | 26.66 | 0.3% / 6.2% | 25.8% (`@0.53`) | 5/15 |
| Frigate+ yolov9t | 320 ONNX | 8.3 | 53.77 | 20.63 | 21.91 | 0.3% / 4.2% | 18.1% (`@0.64`) | 1/15 |
| Frigate+ MobileDet | 320 int8 (Coral) | 5.70 | 48.41 | 13.45 | 15.69 | 2.4% / 19.2% | 7.0% (`@0.81`) | 0/15 |
| COCO yolov9c | 640 ONNX | 150.3 | 39.81 | 30.80 | 33.57 | 0.0% / 8.2% | 25.0% (`@0.52`) | 0/15 |
| COCO yolov9m | 640 ONNX | 122.1 | 36.70 | 32.59 | 33.42 | 0.0% / 7.5% | 26.7% (`@0.43`) | 0/15 |
| COCO yolov9s | 640 ONNX | 45.5 | 32.72 | 28.06 | 30.58 | 0.0% / 8.0% | 21.6% (`@0.59`) | 0/15 |
| COCO yolov9c | 320 ONNX | 42.4 | 45.08 | 41.18 | 43.54 | 0.0% / 7.0% | 27.3% (`@0.40`) | 2/15 |
| COCO yolov9m | 320 ONNX | 36.0 | 43.53 | 39.20 | 37.60 | 0.0% / 7.8% | 29.3% (`@0.40`) | 0/15 |
| COCO yolov9s | 320 ONNX | 15.4 | 39.21 | 27.61 | 31.84 | 0.0% / 7.8% | 28.2% (`@0.40`) | 0/15 |
| COCO yolov9t | 320 ONNX | 8.3 | 44.24 | 20.69 | 22.75 | 0.3% / 6.8% | 25.0% (`@0.40`) | 0/15 |
| v1.0 COCO-only¹ | 320 int8 (Coral) | 9.16 | 40.58 | 21.69 | 24.09 | 0.7% / 0.8% | 25.8% (`@0.40`) | 2/15 |
| MobileDet COCO (Frigate default) | 320 int8 (Coral) | 6.81 | 34.01 | 12.31 | 12.61 | 2.4% / 1.2% | 15.5% (`@0.60`) | 0/15 |

¹ **When to use v1.0:** Only if you run a Google Coral on stock Frigate 0.17 or 0.18 and do **not** want to mount the custom `edgetpu_tfl.py` plugin. For all other Coral setups, **v2.2 slim** is both faster (~6.25 ms vs ~9.16 ms) and substantially more accurate.

## Which v2.2 Model Should I Pick?

- **Google Coral EdgeTPU:** **`v2.2 yolov9s slim`** (`320×320` int8, ~6.25 ms end-to-end on Coral, all ops on-chip, zero off-chip memory).
- **Intel OpenVINO / CPU / Lightweight GPU:** **`v2.2 yolov9s (320)`** or **`v2.2 yolov9m (320)`** (or **`v2.2 yolov9t (320)`** for ultra-low latency).
- **Dedicated GPU / Fast iGPU / Secondlook:** **`v2.2 yolov9c (640)`** (highest overall daytime wAP and wildlife recall, 0/15 tester FP clips) or **`v2.2 yolov9c (320)`** (highest matched-FP recall `R@1%FP = 40.2%` at 320×320).

## Recommended Frigate Threshold

Frigate's `threshold` (default `0.70`) should be adjusted when switching models because different model families are calibrated differently:

- **v2.2 models:** Start at **`0.60`**. v2.2 is conservatively calibrated to keep empty-scene false positives low, so `0.60` recovers substantially more true objects than `0.70` while keeping false alarms near zero.
- **Frigate+ models:** Typically require **`0.70`–`0.80`** to hold the same `≤ 1%` empty-scene false-positive rate.

## How the Benchmarks Work

### 1. Held-Out Surveillance Accuracy (`VIRAT` / `RainSnow` / `RS-gray` wAP)
- **VIRAT (657 crops):** Held-out daytime outdoor surveillance scenes never seen during training.
- **RainSnow (658 crops):** Held-out night and dusk traffic sequences in rain and snow (AAU RainSnow, CC BY 4.0).
- **RS-gray (658 crops):** The same RainSnow crops converted to grayscale as a night-IR stand-in.
- Scored at IoU 0.5 (0–100), averaged across `person` (0.61), `car` (0.36), and `bicycle` (0.03) so every model uses the exact same class weights. Unscored classes (such as v2.2's 18th `animal` class or Frigate+'s extra classes) are ignored rather than penalized.

### 2. Matched-FP Operating Point (`R@1%FP` + Empty-Scene FP)
- **NIR-Empty (298 crops):** Unseen Idaho Camera Traps night-IR empty frames.
- **Static-Empty (400 crops):** Unseen COCO outdoor static background frames with no people/vehicles.
- **`R@1%FP` (`@ thr`):** Person recall on held-out surveillance scenes at the lowest threshold (`≥ 0.40`) where empty-scene person false-positive rate stays `≤ 1.0%`. This gives an apples-to-apples comparison regardless of how aggressively a model scores detections.

### 3. Tester FP Clips (`@ 0.7`)
- 15 real-world false-positive camera clips contributed by Frigate testers (moving trees, rain glare, static shadows) with zero true people. Lower is better (`0/15` = zero false alerts).

## Coral Speed & CPU Int8 Equivalence

- **Slim r6 Coral speed:** **6.25 ms** median end-to-end (`5.88 ms` invoke + host decode), measured on a Coral EdgeTPU (warmup 50, 1000 runs × 5 rounds).
- **CPU int8 stand-in:** Accuracy for int8 TFLite models is measured on the CPU TFLite interpreter, which matches real Coral hardware to within `0.35` wAP points across earlier validation checks.
