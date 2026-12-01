# frigate-detector-edgetpu-yolo9

**GOAL: Accurate object detection for Frigate**

## Background
This repo's original goal (in Nov 2025) was to enable [Frigate](https://github.com/blakeblackshear/frigate) to run a YOLO v9s model on Google Coral EdgeTPU hardware. The YOLO v9s is more accurate than the default MobileDet model included with Frigate. Version 1 of this repo included both the model file (.tflite) and python code for Frigate to use the model for object detection. The version 1 model was trained using COCO image data, which includes mostly well-lit daytime images that have known shortcomings when used to recognize objects in surveillance settings that typically have different camera angles and lighting conditions and subjects. In December 2025, Frigate v0.17 added official support for YOLO v9s models running on Google Coral EdgeTPU, with Frigate's documentation linking to the model file hosted in this repo. In March 2026, the [Frigate+](https://docs.frigate.video/plus/) (paid) subscription added YOLOv9s models for Coral devices to its offering.

***Notable improvements in Version 2 (Dec 2026):
* Fewer object detection errors (false positives, false negatives) achieved by training with additional open data from surveillance cameras.
* Faster detection times running on Google Coral EdgeTPU model achieved through a new slimmed-down modified YOLO v9s structure and simplified output format. The new model output requires the use of a new python module and is not supported by Frigate's current official version (0.18).
* ONNX format model files enable iGPU hardware (eg. OpenVINO, ROCm) to use models trained with surveillance camera images.***

As of December 2026, the EdgeTPU v2 plugin (`edgetpu_tfl.py`) is a separate project not yet incorporated into official Frigate. The v2.2 **ONNX** models use Frigate's v0.18 standard 1-tensor `yolo-generic` format and work directly with Frigate's built-in `onnx` / `openvino` detectors without any custom plugin.

![abbeyroad-detections](https://github.com/user-attachments/assets/a4dfbe6f-2ed3-43f1-9697-6ea119e463fe)

> **Try it in your browser:** Open the [live in-browser ONNX tester](https://dbro.github.io/frigate-detector-edgetpu-yolo9/) to test any v2.2 `.onnx` model locally in your browser on built-in surveillance snapshots or your own camera images.

## Why YOLOv9 and this Plugin?

This repository provides open-licensed **YOLOv9** surveillance models (`18` classes in [`labels-coco17plus1.txt`](labels-coco17plus1.txt)) and a custom detector plugin for [Frigate](https://github.com/blakeblackshear/frigate) enabling the Google Coral Edge TPU to run the slim v2 YOLOv9-s model at ~6.25 ms without modifying Frigate's core source code.

Frigate is an open-source NVR system that supports various detector acceleration hardware, including the Google Coral Edge TPU, Intel OpenVINO, and ONNX/GPU detectors. Compared to the default SSD MobileDet model, running a YOLOv9 model significantly improves detection accuracy and cuts false positives on night, rain, and IR camera footage.

YOLOv9 can run efficiently on the EdgeTPU, and requires a small amount of post-processing by the CPU. This detection method is both high-speed and low-energy, handling approximately 160 detections per second and using only a few Watts of power, while leaving the CPU available for other tasks. Another consideration is minimizing heat produced by the CPU, which can challenge my system's small fan.

There are other YOLO models with incompatible software license terms (eg Ultralytics is licensed with the AGPL). This approach starts from the GPL-licensed YOLOv9 codebase and trains exclusively on open-licensed public datasets. For more information, see [this discussion in Frigate's issues](https://github.com/blakeblackshear/frigate/discussions/15630#discussioncomment-11639733).

## Features

*   **Improved Accuracy & Lower False Positives:** v2.2 outperforms v1.0, v2.0, v2.1, default MobileDet, and same-size Frigate+ models on held-out daytime/night surveillance crops (`VIRAT`, `RainSnow`, `RS-gray`) and matched-FP person recall (`R@1%FP`).
*   **Google Coral Edge TPU Support:** Optimized for efficient inference on Coral devices — ~6.25 ms end-to-end at 320×320 (vs ~6.8 ms for MobileDet and ~9.5 ms for Frigate+ YOLOv9-s).
*   **Full 320×320 & 640×640 ONNX Family:** Standard 1-tensor decoded ONNX models (`[1, 22, 2100]` and `[1, 22, 8400]`) for OpenVINO, ONNX Runtime, and GPU detectors, plus stripped FP16 `.pt` checkpoints for fine-tuning or custom export.
*   **Simple Integration:** Adds the Coral plugin via a Docker volume mount, or drop the `.onnx` directly into Frigate's built-in `onnx` / `openvino` detector.

## Example System Performance

* CPU is Intel 12th Generation i3, 16GB RAM, circa 2022
* Google Coral mini-PCIe card
* 6ms detection speed when running a load test averaging 40 detections per second for images having size 320x320 pixels
* zero skipped frames
* Detector CPU usage varies between 4% and 8%

Regarding CPU usage, all YOLO models (pre YOLO v10) use the CPU during post-processing to decode and de-duplicate the raw results. The slim EdgeTPU model generates box coordinates directly instead of the more complex "DFL" representation of most YOLO models. Box de-duplication is still required as a post-processing step.

## Performance Benchmarks and Model Downloads

Object detection accuracy is measured below using **weighted mAP50** (0–100, higher is better) across `person` (0.61), `car` (0.36), and `bicycle` (0.03) on two held-out surveillance datasets. Because mAP evaluates precision and recall across all confidence thresholds, it compares models fairly regardless of how aggressively each model scores its detections.

* **Daytime mAP (VIRAT):** 657 held-out daytime outdoor surveillance crops.
* **Night/Rain mAP (RainSnow):** 658 held-out night and dusk traffic surveillance crops in rain and snow.

> **Note on these benchmarks:** These accuracy metrics are unofficial and come from public image datasets that are similar to the data used to train v2.2. The Frigate+ scores here likely underestimate its real-world accuracy and versatility, because Frigate+ is trained on a much larger dataset of real camera images contributed by Frigate users. The "v2.2" models offered here are intended as a middle ground between the basic default models trained only on COCO images and the specialized proprietary Frigate+ models that require paid subscription to Frigate+.

| Model | Format | Detection time | Daytime mAP (VIRAT) | Night/Rain mAP (RainSnow) |
|---|---|---:|---:|---:|
| **[v2.2 yolov9s slim](https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-s-relu6-sl22_320_int8_edgetpu.tflite)** | 320 int8 tflite (Coral) | **6.25 ms** | 63.4 | 39.8 |
| [v1.0 yolov9s COCO-only](https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v1.0/yolov9-s-relu6-best_320_int8_edgetpu.tflite) | 320 int8 tflite (Coral) | 9.16 ms | 40.6 | 21.7 |
| MobileDet COCO (Frigate default) | 320 int8 tflite (Coral) | 6.81 ms | 34.0 | 12.3 |
| [v2.2 yolov9c](https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-c-v22-best_640.onnx) | 640 ONNX (iGPU) | 149.1 ms | **66.3** | 40.9 |
| [v2.2 yolov9m](https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-m-v22-best_640.onnx) | 640 ONNX (iGPU) | 121.0 ms | 62.4 | 34.0 |
| [v2.2 yolov9s](https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-s-v22-best_640.onnx) | 640 ONNX (iGPU) | 38.9 ms | 60.4 | 34.3 |
| [v2.2 yolov9c](https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-c-v22-best_320.onnx) | 320 ONNX (iGPU) | 42.2 ms | 64.3 | 41.7 |
| [v2.2 yolov9m](https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-m-v22-best_320.onnx) | 320 ONNX (iGPU) | 41.2 ms | 62.8 | **43.5** |
| [v2.2 yolov9s](https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-s-v22-best_320.onnx) | 320 ONNX (iGPU) | 12.9 ms | 62.9 | 33.8 |
| [v2.2 yolov9t](https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-t-v22-best_320.onnx) | 320 ONNX (iGPU) | **6.3 ms** | 57.0 | 26.7 |
| Frigate+ yolov9c | 640 ONNX (iGPU) | 150.6 ms | 55.8 | 30.0 |
| Frigate+ yolov9m | 640 ONNX (iGPU) | 122.2 ms | 52.6 | 25.7 |
| Frigate+ yolov9s | 640 ONNX (iGPU) | 46.0 ms | 53.7 | 25.8 |
| Frigate+ yolov9c | 320 ONNX (iGPU) | 42.3 ms | 57.7 | 33.0 |
| Frigate+ yolov9m | 320 ONNX (iGPU) | 35.7 ms | 56.1 | 27.9 |
| Frigate+ yolov9s | 320 ONNX (iGPU) | 15.4 ms | 54.6 | 28.0 |
| Frigate+ yolov9t | 320 ONNX (iGPU) | 8.3 ms | 53.8 | 20.6 |
| COCO yolov9c | 640 ONNX (iGPU) | 150.3 ms | 39.8 | 30.8 |
| COCO yolov9m | 640 ONNX (iGPU) | 122.1 ms | 36.7 | 32.6 |
| COCO yolov9s | 640 ONNX (iGPU) | 45.5 ms | 32.7 | 28.1 |
| COCO yolov9c | 320 ONNX (iGPU) | 42.4 ms | 45.1 | 41.2 |
| COCO yolov9m | 320 ONNX (iGPU) | 36.0 ms | 43.5 | 39.2 |
| COCO yolov9s | 320 ONNX (iGPU) | 15.4 ms | 39.2 | 27.6 |
| COCO yolov9t | 320 ONNX (iGPU) | 8.3 ms | 44.2 | 20.7 |

* **Recommended Frigate `threshold` for v2.2:** Start around **`0.60`** (lower than Frigate's default `0.70`, because v2.2 is conservatively calibrated to keep empty-scene false positives low).

For ONNX models, there are two resolutions available and Frigate documentation recommends using the 320x320 version instead of 640x640. There are four model complexity levels: **t**iny, **s**mall, **m**edium, and **c**ompact, with generally increasing accuracy and computational effort.

The detection times shown in the table were measured on an Intel 12th generation i3-12100 CPI with iGPU UHD Graphics 770.

Full breakdown (including grayscale IR stand-in, empty-scene FP rates, and tester FP clips): [`benchmark/RESULTS.md`](benchmark/RESULTS.md).

### PyTorch Checkpoints (`.pt`, stripped FP16)
* Stripped inference/fine-tuning `.pt` weights for all 8 v2.2 models are included in the release assets for users who want to fine-tune on custom cameras or export to TensorRT, RKNN, CoreML, etc.

## Data used for training and evaluating v2.2

Frigate monitors fixed surveillance cameras in daytime, rain, dusk, and night IR conditions. v2.2 was trained on a 57.5k true-640px open-licensed dataset combining:

- **VIRAT**: daytime outdoor surveillance ([VIRAT Video Dataset](https://viratdata.org/)). Held-out scenes are strictly excluded from training.
- **RainSnow**: night and dusk traffic cameras in rain and snow ([AAU RainSnow](https://www.kaggle.com/datasets/aalborguniversity/aau-rainsnow), CC BY 4.0). Held-out sequences are strictly excluded from training.
- **COCO 2017 & OpenImages**: stratified subsets filtered to the 18-class surveillance & wildlife map ([`labels-coco17plus1.txt`](labels-coco17plus1.txt)).
- **Night IR / Low-Light & Wildlife**: FLIR, LLVIP, ExDark, and disjoint Caltech / Idaho Camera Traps (including 2,000 empty Night-NIR hard negatives to suppress night IR false positives).

## Prerequisites

Before you begin, ensure you have:

* **A running Frigate v0.18 installation:** The Coral plugin has been tested with Frigate **v0.18.2**. (The v2.2 `.onnx` models work with Frigate's built-in `onnx` / `openvino` detectors.)
* **Google Coral Edge TPU** (for the `.tflite` EdgeTPU model) **or** an OpenVINO / ONNX / GPU detector (for the `.onnx` models).

## Installation (Coral EdgeTPU)

Follow these steps to integrate the replacement `edgetpu_tfl.py` plugin and v2.2 EdgeTPU model into your Frigate setup.

### 1. Download the Model Weights, Plugin File and Class Label File

Create a directory on your host system to store the plugin file. For example, `/opt/frigate-plugins/`:

```bash
sudo mkdir -p /opt/frigate-plugins
cd /opt/frigate-plugins
# download weights
sudo wget https://github.com/dbro/frigate-detector-edgetpu-yolo9/releases/download/v2.2/yolov9-s-relu6-sl22_320_int8_edgetpu.tflite
# download plugin
sudo wget https://raw.githubusercontent.com/dbro/frigate-detector-edgetpu-yolo9/main/edgetpu_tfl.py
# download labels
sudo wget https://raw.githubusercontent.com/dbro/frigate-detector-edgetpu-yolo9/main/labels-coco17plus1.txt
```

### 2. Update docker-compose.yml

Add volume mounts to your Frigate service in `docker-compose.yml`:

```yaml
# ... other services ...
frigate:
  # ... other frigate configurations ...
  volumes:
    # ... existing volumes ...
    - /opt/frigate-plugins/edgetpu_tfl.py:/opt/frigate/frigate/detectors/plugins/edgetpu_tfl.py:ro
    - /opt/frigate-plugins/labels-coco17plus1.txt:/opt/frigate/models/labels-coco17plus1.txt:ro
    - /opt/frigate-plugins/yolov9-s-relu6-sl22_320_int8_edgetpu.tflite:/opt/frigate/models/yolov9-s-relu6-sl22_320_int8_edgetpu.tflite:ro
  # ... rest of frigate service ...
```

After modifying `docker-compose.yml`, restart your Frigate container:

```bash
docker-compose down
docker-compose up -d
```

### 3. Configure Frigate's config.yml

In your `config.yml`, point `model` to the v2.2 EdgeTPU model and label map:

```yaml
model:
  model_type: yolo-generic
  labelmap_path: /opt/frigate/models/labels-coco17plus1.txt
  path: /opt/frigate/models/yolov9-s-relu6-sl22_320_int8_edgetpu.tflite
  width: 320
  height: 320
detectors:
  coral:
    type: edgetpu
    # ... other detector settings ...
```

*(For v2.2 **ONNX** models on OpenVINO / ONNX Runtime / GPU, mount the `.onnx` and `labels-coco17plus1.txt` without `edgetpu_tfl.py`, set `model_type: yolo-generic`, and set `width`/`height` to `320` or `640` to match the model.)*

### 4. Restart Frigate and Check Performance

Save the Frigate configuration and rexstart Frigate.

* Are there any error messages in Frigate logs during startup?
* What is the inference speed reported in Frigate's System Metrics page?
* What is the level of Detector CPU Usage?
* Are there any skipped frames?
* How many detection errors do you observe? Look for both false positives and false negatives.

## How it Works With Frigate

This modified version of edgetpu_tfl.py replaces the standard version of the plugin and acts as an intermediary. When Frigate requests a detection:

1. Frigate's standard Edge TPU handler passes the image frame to the plugin.
2. The plugin loads your specified YOLO model.
3. It performs inference on the Edge TPU.
4. It then post-processes the raw output from the YOLO model to transform it into the format expected by Frigate (e.g., converting bounding box coordinates, handling confidence scores).
5. The processed detections are returned to Frigate.

Note that Frigate does not automatically send the entire image from the camera to the detector. Instead, it looks for areas in the image that changed from previous frames, and sends only these regions with motion to the detector. There can be more than one region sent per frame from the camera. For example, on a still day, a region might be tightly cropped around a cat walking across a lawn. On a windy autumn day with many leaves or rain creating motion in the overall image, the region of motion could be the entire image or there could be multiple regions sent to the detector. Frigate next resizes the region to match the detection model's input size, then sends it to the detector.

To understand how Frigate uses motion to trigger object detection processing, see [this explanation in the Frigate FAQ](https://docs.frigate.video/configuration/masks/#further-clarification) and a live view of motion regions is in Frigate's "Debug" view in the Settings page..

## Lessons Learned Getting YOLO v9 to Run on Google Coral

It is possible to convert the pre-trained weights for YOLO from PyTorch format to ONNX and then to TFLite and then compile for EdgeTPU, which runs on Google Coral. However, simple conversions of the models available for download perform poorly on the Coral, because it uses operations that are not appropriate for the 8-bit limitation of Google Coral. This leads to a total loss of information and zero detections. The following changes to the YOLO model structure enable the information to be preserved accurately through the sequence of operations run on Google Coral. The goal is to let the Coral perform all the convolution operations, and then send the data for post-processing on the CPU.

* **ReLU6 activation** should be used instead of SiLU activation. It is smaller and faster than SiLU, and quantizes better. Hardswish is another option, which is slower and more accurate.
* **Slim head can achieve comparable accuracy** It has fewer operations and removes the need for off-chip memory use.
* **Send Logit scores** to the CPU for post-processing to transform them into probabilities. The Coral cannot do the sigmoid() transformation.
* **Send simple box coordinates** to the CPU for post-processing instead of "DFL" box location probabilities. Frigate does not need probabilistic box coordinates.
* **Run Non-Maximum Supression (NMS) on the CPU** because the Coral cannot run these operations efficiently.
* **Data size limits are tricky.** For example, using a non-standard order of dimensions (BNC) in the boxes tensor enables it to run entirely on the TPU, but with the standard order (BCN) some operations must either run on the CPU or be done repeatedly on smaller chunks. Coral has a limited amount of on-chip RAM for caching the intermediate results of the operations, and if it needs more it will use the (slower) system RAM.
* **Post-processing takes time** Careful post-processing reduced the overall detection time by about 2ms.

Applying those lessons lets the Google Coral run all of the convolutiuon operations on its TPU for a YOLO v9 "s" slimmed model with size 320x320 pixels. The resulting model uses no off-chip RAM, which would slow down the process.

## Contributing

This project is open-source. If you find issues or have improvements, feel free to open an issue or submit a pull request.

## References

* [https://github.com/blakeblackshear/frigate](https://github.com/blakeblackshear/frigate)
* [https://github.com/WongKinYiu/yolov9/tree/main](https://github.com/WongKinYiu/yolov9/tree/main)
* [https://engineering.cloudflight.io/quantized-yolo-for-edge-solutions](https://engineering.cloudflight.io/quantized-yolo-for-edge-solutions)

## License
This project is licensed under the MIT License. See the LICENSE file for details.
