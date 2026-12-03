from pathlib import Path
from typing import Any, Sequence
import cv2
import matplotlib
import numpy as np
from avd.eval.distance import DistanceBand, assign_distance_band, estimate_distance_m
from avd.eval.metrics import FrameEvalSample, match_frame_detections

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HEADER_HEIGHT_PX = 44
COLOR_TP = (255, 220, 40)
COLOR_FP = (60, 60, 255)
COLOR_FN = (60, 220, 80)


def _draw_box_with_tag(
    canvas: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    color: tuple[int, int, int],
    tag: str,
    header_offset: int,
    show_tag: bool = True,
) -> None:
    h_img, w_img = canvas.shape[:2]
    x1 = max(0, min(w_img - 1, int(round(box_xyxy[0]))))
    y1 = max(0, min(h_img - 1, int(round(box_xyxy[1])) + header_offset))
    x2 = max(0, min(w_img - 1, int(round(box_xyxy[2]))))
    y2 = max(0, min(h_img - 1, int(round(box_xyxy[3])) + header_offset))
    if x2 <= x1 or y2 <= y1:
        return
    thickness = 1 if min(x2 - x1, y2 - y1) < 28 else 2
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
    if not show_tag or not tag:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.36
    (tw, th), baseline = cv2.getTextSize(tag, font, scale, 1)
    text_y = y1 - 3 if y1 - th - 5 >= header_offset else min(h_img - 2, y2 + th + 4)
    text_x = max(0, min(w_img - tw - 4, x1))
    cv2.rectangle(canvas, (text_x, text_y - th - 2), (text_x + tw + 3, text_y + baseline), (20, 20, 20), -1)
    cv2.putText(canvas, tag, (text_x + 1, text_y), font, scale, color, 1, cv2.LINE_AA)


def render_eval_frame(
    image_bgr: np.ndarray,
    sample: FrameEvalSample,
    conf_threshold: float,
    iou_threshold: float = 0.50,
    ref_width_m: float = 1.8,
    fov_deg: float = 78.0,
    size_mode: str = "width",
    min_size_px: float = 1.0,
    show_tags: bool = True,
) -> np.ndarray:
    canvas = cv2.copyMakeBorder(
        image_bgr,
        HEADER_HEIGHT_PX,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    preds_conf = sorted(
        (d for d in sample.predictions if d.score >= conf_threshold),
        key=lambda d: d.score,
        reverse=True,
    )
    matched_pairs, unmatched_preds, unmatched_gt = match_frame_detections(
        sample.gt_boxes,
        preds_conf,
        iou_threshold=iou_threshold,
    )

    for pred_idx, gt_idx in matched_pairs:
        det = preds_conf[pred_idx]
        dist_m = estimate_distance_m(
            sample.gt_boxes[gt_idx],
            sample.img_w,
            sample.img_h,
            ref_width_m=ref_width_m,
            fov_deg=fov_deg,
            size_mode=size_mode,
            min_size_px=min_size_px,
        )
        _draw_box_with_tag(
            canvas,
            (det.x1, det.y1, det.x2, det.y2),
            COLOR_TP,
            f"{det.score:.2f} {dist_m:.0f}m",
            HEADER_HEIGHT_PX,
            show_tag=show_tags,
        )

    for pred_idx in unmatched_preds:
        det = preds_conf[pred_idx]
        box = (det.x1, det.y1, det.x2, det.y2)
        dist_m = estimate_distance_m(
            box,
            sample.img_w,
            sample.img_h,
            ref_width_m=ref_width_m,
            fov_deg=fov_deg,
            size_mode=size_mode,
            min_size_px=min_size_px,
        )
        _draw_box_with_tag(
            canvas,
            box,
            COLOR_FP,
            f"FP {dist_m:.0f}m",
            HEADER_HEIGHT_PX,
            show_tag=show_tags,
        )

    for gt_idx in unmatched_gt:
        gt_box = sample.gt_boxes[gt_idx]
        dist_m = estimate_distance_m(
            gt_box,
            sample.img_w,
            sample.img_h,
            ref_width_m=ref_width_m,
            fov_deg=fov_deg,
            size_mode=size_mode,
            min_size_px=min_size_px,
        )
        _draw_box_with_tag(
            canvas,
            gt_box,
            COLOR_FN,
            f"FN {dist_m:.0f}m",
            HEADER_HEIGHT_PX,
            show_tag=show_tags,
        )

    header = (
        f"{sample.frame_id} | t={sample.timestamp_sec:.1f}s | conf>={conf_threshold:.2f} | "
        f"TP:{len(matched_pairs)} FP:{len(unmatched_preds)} FN:{len(unmatched_gt)} | "
        f"[Cyan=TP Red=FP Green=FN]"
    )
    cv2.putText(
        canvas,
        header,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def select_sample_frame_indices(
    samples: Sequence[FrameEvalSample],
    num_frames: int = 6,
    far_min_m: float = 200.0,
    far_max_m: float = 400.0,
    ref_width_m: float = 1.8,
    fov_deg: float = 78.0,
    size_mode: str = "width",
    min_size_px: float = 1.0,
) -> list[int]:
    n = len(samples)
    if n == 0 or num_frames <= 0:
        return []
    if n <= num_frames:
        return list(range(n))

    selected = sorted({int(round(v)) for v in np.linspace(0, n - 1, num_frames)})
    far_band = [DistanceBand("far", far_min_m, far_max_m)]
    far_counts: list[tuple[int, int]] = []
    for idx, sample in enumerate(samples):
        cnt = 0
        for box in sample.gt_boxes:
            dist = estimate_distance_m(
                box,
                sample.img_w,
                sample.img_h,
                ref_width_m=ref_width_m,
                fov_deg=fov_deg,
                size_mode=size_mode,
                min_size_px=min_size_px,
            )
            if assign_distance_band(dist, far_band) is not None:
                cnt += 1
        if cnt > 0:
            far_counts.append((idx, cnt))

    if far_counts and all(dict(far_counts).get(idx, 0) == 0 for idx in selected):
        best_far_idx = max(far_counts, key=lambda item: item[1])[0]
        candidates = [idx for idx in selected if 0 < idx < n - 1] or selected
        replace_idx = min(candidates, key=lambda idx: abs(idx - best_far_idx))
        selected = sorted({*(i for i in selected if i != replace_idx), best_far_idx})
    return selected


def plot_distance_profile(
    profile_bins: Sequence[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(item["band"]) for item in profile_bins]
    x = np.arange(len(labels))

    fa_vals = [float(item["false_alarms_per_min"]) for item in profile_bins]
    recalls = [float(item["detection_rate"]) for item in profile_bins]
    precisions = [float(item["precision"]) for item in profile_bins]
    map_vals = [float(item["map50"]) for item in profile_bins]

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(11, 7.8), sharex=True)

    bars_fa = ax_top.bar(x, fa_vals, width=0.52, color="#ef4444", alpha=0.88)
    ax_top.set_ylabel("False alarms / min")
    ax_top.set_title("Eval Distance Profile (50m Bins)")
    ax_top.grid(axis="y", linestyle="--", alpha=0.4)
    max_fa = max(fa_vals) if fa_vals else 1.0
    ax_top.set_ylim(0.0, max(10.0, max_fa * 1.28))
    for bar, item in zip(bars_fa, profile_bins):
        fa = float(item["false_alarms_per_min"])
        fp_n = int(item["fp"])
        gt_n = int(item["gt_count"])
        ttfd = item["time_to_first_detection_s"]
        ttfd_str = "No GT" if gt_n == 0 else (f"TTFD {ttfd:.1f}s" if ttfd is not None else "TTFD N/A")
        note = f"{fa:.0f}/m ({fp_n} FP)\n{ttfd_str}"
        ax_top.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.02 * ax_top.get_ylim()[1],
            note,
            ha="center",
            va="bottom",
            fontsize=8,
        )

    width = 0.26
    ax_bot.bar(x - width, recalls, width=width, label="Detection rate (Recall)", color="#10b981")
    ax_bot.bar(x, precisions, width=width, label="Precision", color="#f59e0b")
    ax_bot.bar(x + width, map_vals, width=width, label="mAP@0.5", color="#3b82f6")
    ax_bot.set_ylabel("Score")
    ax_bot.set_xlabel("Estimated distance band (m)")
    ax_bot.set_ylim(0.0, 1.18)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(labels)
    ax_bot.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bot.legend(loc="upper right")
    for idx, item in enumerate(profile_bins):
        gt_n = int(item["gt_count"])
        tp_n = int(item["tp"])
        lbl = f"{tp_n}/{gt_n}" if gt_n > 0 else "0/0"
        top_y = max(recalls[idx], precisions[idx], map_vals[idx])
        ax_bot.text(
            x[idx],
            top_y + 0.025,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig.savefig(dst, dpi=180)
    plt.close(fig)
    return dst


def render_eval_video(
    image_paths: Sequence[Path],
    samples: Sequence[FrameEvalSample],
    out_path: str | Path,
    conf_threshold: float,
    fps: float = 2.0,
    iou_threshold: float = 0.50,
    ref_width_m: float = 1.8,
    fov_deg: float = 78.0,
    size_mode: str = "width",
    min_size_px: float = 1.0,
) -> Path:
    if not image_paths or len(image_paths) != len(samples):
        raise ValueError("image_paths and samples must be non-empty and equal in length")
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None
    try:
        for img_path, sample in zip(image_paths, samples):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise FileNotFoundError(f"Eval image not found: {img_path}")
            frame = render_eval_frame(
                bgr,
                sample,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                ref_width_m=ref_width_m,
                fov_deg=fov_deg,
                size_mode=size_mode,
                min_size_px=min_size_px,
            )
            if writer is None:
                fh, fw = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(dst), fourcc, float(fps), (fw, fh))
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open video writer for {dst}")
            writer.write(frame)
    finally:
        if writer is not None:
            writer.release()
    return dst