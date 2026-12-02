# Aerial Vehicle Detection

Single-class (`vehicle`) onboard detector under 500,000 parameters, evaluated across `0-200 m` and `200-400 m` distance bands.

## Data

Frames were extracted at `2.0 FPS` with clip-level isolation instead of splitting within clips.

For evaluation I replaced the [provided clip (32179597)](pexels.com/video/32179597) with [Pexels 16354206](https://www.pexels.com/video/aerial-view-of-highway-on-sunny-day-38510169/) (`1080x1920`, trimmed to `30.0 s` at `30 FPS`, metrics on `60` keyframes at `2.0 FPS`). Using pinhole estimation ($d = f_{\text{px}} \cdot 1.8 / w_{\text{px}}$, `FOV = 78°`), [32179597](https://www.pexels.com/video/32179597/) only contains close-range vehicles (`12-41 m`, `0` targets in `200-400 m`), whereas [16354206](https://www.pexels.com/video/16354206/) covers `27-259 m` (`437` boxes in `0-200 m`, `60` in `200-400 m`). `eval` is excluded from all training and threshold decisions.

## Labels

**Auto-labeling strategy (`scripts/02_auto_label.py`, `configs/labeling.yaml`):** Pre-labels (`data/labels_raw/`) were generated using COCO `yolo26x.pt` (`{car, motorcycle, bus, truck} -> vehicle`), `conf = 0.18` with full-frame multi-scale (`[1280, 3840]`) and rotation TTA (`[0°, 90°, 270°]`) merged via `NMS(0.45)`. Rotations recovered vertical vehicles missed at `0°`.

**Manual QA & minimum target size policy:** All `245` frames (`60` `eval` keyframes for QA budget; full `30 FPS` run at inference) were verified in CVAT (`data/labels_clean/`). To stay under the `500k` parameter limit while keeping small-target resolution, `P5` (`stride 32`) was removed and replaced with `P2` (`P2/P3/P4`, strides `4/8/16`) at `imgsz = 1280`. Downscaling `1080p` (`÷1.5`) and `4K` (`÷3.0`) inputs to `1280` compresses objects smaller than `6x10 px` (`1080p`) and `12x20 px` (`4K`) below `4x6.7 px` — under `1` feature cell even on `P2` (`stride 4`), leaving no learnable features across `P1-P4`. Consequently, specks below those sizes (beyond `~356 m` at `78°` FOV) were skipped during QA.

| Clip | Split | Res | Frames | Raw | Clean | Unchanged | Fixed | Removed | Added |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [train_a](https://www.pexels.com/video/8968356/) | `train` | `1920x1080` | `39` | `1,173` | `1,294` | `860` | `207` | `106` | `227` |
| [train_b](https://www.pexels.com/video/5382494/) | `train` | `3840x2160` | `63` | `828` | `537` | `497` | `19` | `312` | `21` |
| [train_d](https://www.pexels.com/video/3405804/) | `train` | `3840x2160` | `49` | `4,031` | `3,451` | `2,012` | `394` | `1,625` | `1,045` |
| [train_c](https://www.pexels.com/video/8457857/) | `val` | `3840x2160` | `34` | `1,097` | `847` | `791` | `45` | `261` | `11` |
| [eval](https://www.pexels.com/video/aerial-view-of-highway-on-sunny-day-38510169/) | `eval` | `1080x1920` | `60` | `789` | `497` | `485` | `11` | `293` | `1` |
| **Total** | | | **245** | **7,918** | **6,626** | **4,645** | **676** | **2,597** | **1,305** |

Greedy 1-to-1 `IoU` matching (`Unchanged >= 0.98`, `Fixed 0.30..0.98`); `Removed` combines false positives and sub-threshold (`> 356 m`) specks.