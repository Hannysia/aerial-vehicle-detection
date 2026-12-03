# Aerial Vehicle Detection

Single-class (`vehicle`) onboard detector under `500,000` parameters (`418,155` params), evaluated across `0-200 m` and `200-400 m` distance bands.

## Demo

<div align="center">

<video src="https://github.com/user-attachments/assets/9b6166b5-845b-4b40-ac77-f6ed54186410" width="720" controls></video>

</div>

<<<<<<< Updated upstream
- **Split-view 30s demo:** full `1080x1920` scene on the left (`Cyan <200m`, `Magenta >=200m`) paired with a `1.8x` far-corridor zoom on the right showing distance and confidence tags.
=======
- **[Split-view 30s demo](outputs/eval_video/eval_detections.mp4):** full `1080x1920` scene on the left (`Cyan <200m`, `Magenta >=200m`) paired with a `1.8x` far-corridor zoom on the right showing distance and confidence tags.
>>>>>>> Stashed changes

## Results

| Band | GT | Pred | TP | FP | FN | Detection Rate | Precision | F1 | FA / min | Mean TTFD (Tracks) | mAP@0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0-200m` | 437 | 893 | 387 | 506 | 50 | **88.56%** | 43.34% | 0.5820 | 1012.0 | **0.325s** (`20/26`) | 0.6793 |
| `200-400m` | 60 | 113 | 39 | 74 | 21 | **65.00%** | 34.51% | 0.4509 | 148.0 | **0.000s** (`9/11`) | 0.4876 |
| **Overall** | **497** | **1,006** | **426** | **580** | **71** | **85.71%** | **42.35%** | **0.5669** | **1160.0** | **0.2955s** (`22/30`) | **0.6551** |

- **50m breakdown ([eval_metrics.json](outputs/reports/eval_metrics.json)):** `50-100m` reaches `97.08%` Detection Rate (`P = 36.64%`, `mAP@0.5 = 0.8440`, `11/11` tracks), `150-200m` reaches `82.86%` Precision (`DR = 80.56%`, `mAP@0.5 = 0.8087`), `200-250m` keeps `66.10%` Detection Rate (`P = 60.94%`, `mAP@0.5 = 0.6596`, `9/10` tracks), while `0-50m` has `25.43%` Precision (`173 FP`) from roadside clutter and close vehicle box splits.

![Distance Profile](outputs/reports/eval_distance_profile.png)

## Model, Training & Calibration

- **Tiny `P2-P4` architecture ([configs/model_tiny.yaml](configs/model_tiny.yaml)):** `418,155` params, single-head `Detect` (`end2end: False` with `NMS(0.45)`, removing the second one-to-one branch + `reg_max = 1`). Removed `P5` (`stride 32`), narrowed `P4` to `80` channels, and shifted the feature pyramid to `P2/P3/P4` (`strides [4, 8, 16]`) at `imgsz = 1280` to preserve distant tiny targets.
- **Training ([04_train_colab.ipynb](notebooks/04_train_colab.ipynb)):** Partial backbone transfer from COCO `yolo26n.pt`, `120` epochs (`patience = 0`, `batch = 8`, `nbs = 16`, `AdamW` `lr0 = 0.002`, `cos_lr = true`, `mosaic = 0.8` closed at epoch `105`, `degrees = 15.0`, `flipud = 0.5`). Best `val` checkpoint at **epoch 62**: `P = 0.6963`, `R = 0.5207`, `mAP50 = 0.5368`, `mAP50-95 = 0.2615`.
- **Threshold calibration (`val` only):** Swept `conf` over `[0.05..0.65]` (`nms_iou = 0.45`, `iou_match = 0.50`) on [train_c](https://www.pexels.com/video/8457857/) (`34` frames, `847` GT boxes). Peak `F1 = 0.6134` at **`conf = 0.20`** (`Precision = 0.6967`, `Recall = 0.5478`, `464 TP / 202 FP / 383 FN`).

![Training Curves](outputs/reports/training/results.png)

## Data

- **Isolation & splits:** Frames extracted at `2.0 FPS` with clip-level isolation (`train`: [train_a](https://www.pexels.com/video/8968356/), [train_b](https://www.pexels.com/video/5382494/), [train_d](https://www.pexels.com/video/3405804/); `val`: [train_c](https://www.pexels.com/video/8457857/), `3840x2160`, `34` frames, `847` vehicles; `eval`: separate clip).
- **Eval clip replacement & distance model:** Distance per box uses pinhole projection (`d = f_px * w_ref / w_px`, `f_px = max(W, H) / (2 * tan(FOV / 2))`), assuming `FOV = 78°` (typical wide-angle aerial optics) and `w_ref = 1.8 m` along bbox horizontal width `w_px` (less distorted by camera pitch than vehicle length along vertical lanes). Under this check, the provided test clip [32179597](https://www.pexels.com/video/32179597/) only spans `12-41 m` (`0` targets in `200-400 m`), so it was replaced with [Pexels 16354206](https://www.pexels.com/video/aerial-view-of-highway-on-sunny-day-38510169/) (`1080x1920`, trimmed to `30.0s`, `60` keyframes at `2.0 FPS`, spanning `27-259 m`: `437` boxes in `0-200 m`, `60` in `200-400 m`).
- **Eval samples (`Predictions` vs `GT` in `outputs/eval_frames/`):**

| `t = 6.0s` (`TP: 5, FP: 10, FN: 0`) — highway to `237 m` | `t = 17.5s` (`TP: 10, FP: 10, FN: 1`) — multi-lane to `213 m` |
| :---: | :---: |
| ![eval_000180](outputs/eval_frames/eval_000180_eval.jpg) | ![eval_000525](outputs/eval_frames/eval_000525_eval.jpg) |

## Labels

**Auto-labeling strategy (`scripts/02_auto_label.py`, `configs/labeling.yaml`):** Pre-labels (`data/labels_raw/`) were generated using COCO `yolo26x.pt` (`{car, motorcycle, bus, truck} -> vehicle`), `conf = 0.18` with full-frame multi-scale (`[1280, 3840]`) and rotation TTA (`[0°, 90°, 270°]`) merged via `NMS(0.45)`. Rotations recovered vertical vehicles missed at `0°`.

**Manual QA & minimum target size policy:** All `245` frames (`60` `eval` keyframes for QA) were verified in CVAT. Downscaling `1080p` (`÷1.5`) and `4K` (`÷3.0`) inputs to `1280` compresses objects smaller than `6x10 px` (`1080p`) and `12x20 px` (`4K`) below `4x6.7 px` — under `1` feature cell on `P2` (`stride 4`), so specks beyond `~356 m` were skipped during QA.

| Clip | Split | Res | Frames | Raw | Clean | Unchanged | Fixed | Removed | Added |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [train_a](https://www.pexels.com/video/8968356/) | `train` | `1920x1080` | `39` | `1,173` | `1,294` | `860` | `207` | `106` | `227` |
| [train_b](https://www.pexels.com/video/5382494/) | `train` | `3840x2160` | `63` | `828` | `537` | `497` | `19` | `312` | `21` |
| [train_d](https://www.pexels.com/video/3405804/) | `train` | `3840x2160` | `49` | `4,031` | `3,451` | `2,012` | `394` | `1,625` | `1,045` |
| [train_c](https://www.pexels.com/video/8457857/) | `val` | `3840x2160` | `34` | `1,097` | `847` | `791` | `45` | `261` | `11` |
| [eval](https://www.pexels.com/video/aerial-view-of-highway-on-sunny-day-38510169/) | `eval` | `1080x1920` | `60` | `789` | `497` | `485` | `11` | `293` | `1` |
| **Total** | | | **245** | **7,918** | **6,626** | **4,645** | **676** | **2,597** | **1,305** |

Greedy 1-to-1 `IoU` matching (`Unchanged >= 0.98`, `Fixed 0.30..0.98`); `Removed` combines false positives and sub-threshold (`> 356 m`) specks.

## Evaluation Protocol & Error Analysis

- **Protocol:** `60` keyframes linked into `30` GT tracks via full optical flow ([eval_tracks.json](data/labels_clean/eval_tracks.json)); Mean TTFD averages `(t_first_TP - t_first_GT)` per track. Greedy 1-to-1 matching uses `IoU >= 0.50` at `conf = 0.20` (`mAP@0.5` down to `conf = 0.01`).
- **Observed failure modes:**
  1. Roadside white shed/roof FPs due to overhead `val` (`train_c`) vs oblique-highway `eval` domain shift (`FA/min = 1160.0`).
  2. Duplicate/split boxes on close bottom-edge trucks (`0-50m` Precision `25.43%`).
  3. Sparse `250-400m` GT (`1` GT box vs `49` horizon/speck FPs).
- **Next improvements:** Hard-negative mining on roadside structures, temporal persistence gating (`N-of-M` frames across video) to suppress isolated static FPs without lowering recall, and tiled/`1920px` inference or high-altitude training clips targeting `250-400m`.

## Reproduce & Verify

Source videos are hosted on [Hugging Face Datasets](https://huggingface.co/datasets/hannusia123123/aerial-vehicle-detection-videos) (`configs/data.yaml`).

```powershell
pip install -e .[dev]
python scripts/00_download_data.py
python -m pytest -q
python scripts/01_prepare_data.py
python scripts/02_auto_label.py
python scripts/04_train.py
python scripts/05a_build_eval_tracks.py
python scripts/05_evaluate.py
python scripts/05b_render_demo_video.py
```

Key artifacts: [weights/best.pt](weights/best.pt), [outputs/reports/val_calibration.json](outputs/reports/val_calibration.json), [outputs/reports/eval_metrics.json](outputs/reports/eval_metrics.json), [outputs/eval_video/eval_detections.mp4](outputs/eval_video/eval_detections.mp4).
