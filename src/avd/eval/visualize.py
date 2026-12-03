import importlib.util
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence
import cv2
import matplotlib
import numpy as np
from avd.eval.distance import DistanceBand, assign_distance_band, estimate_distance_m
from avd.eval.metrics import FrameEvalSample, match_frame_detections
from avd.labeling.auto_label import Detection

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HEADER_HEIGHT_PX = 44
COLOR_TP = (255, 220, 40)
COLOR_FP = (60, 60, 255)
COLOR_FN = (60, 220, 80)
COLOR_NEAR = (255, 220, 40)
COLOR_FAR = (235, 70, 255)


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

    ttfd_vals = [
        float(item["time_to_first_detection_s"]) if item["time_to_first_detection_s"] is not None else 0.0
        for item in profile_bins
    ]
    recalls = [float(item["detection_rate"]) for item in profile_bins]
    precisions = [float(item["precision"]) for item in profile_bins]
    map_vals = [float(item["map50"]) for item in profile_bins]

    fig, (ax_ttfd, ax_scores) = plt.subplots(1, 2, figsize=(12.5, 4.3))

    bars_ttfd = ax_ttfd.bar(x, ttfd_vals, width=0.55, color="#2563eb", alpha=0.9)
    ax_ttfd.set_title("Time to First Detection vs Distance")
    ax_ttfd.set_ylabel("Mean time to first detection (s)")
    ax_ttfd.set_xlabel("Distance band (m)")
    ax_ttfd.set_xticks(x)
    ax_ttfd.set_xticklabels(labels, fontsize=8, rotation=20)
    ax_ttfd.grid(axis="y", linestyle="--", alpha=0.4)
    max_ttfd = max(ttfd_vals) if ttfd_vals else 0.5
    ax_ttfd.set_ylim(0.0, max(0.5, max_ttfd * 1.38))
    for bar, item in zip(bars_ttfd, profile_bins):
        gt_n = int(item["gt_count"])
        ttfd = item["time_to_first_detection_s"]
        tr_det = item.get("tracks_detected")
        tr_tot = item.get("tracks_total")
        if gt_n == 0:
            note = "No GT"
        elif ttfd is None:
            note = f"N/A\n({tr_det}/{tr_tot})" if tr_tot is not None else f"N/A\n(0/{gt_n})"
        elif tr_tot is not None:
            note = f"{ttfd:.2f}s\n({tr_det}/{tr_tot})"
        else:
            note = f"{ttfd:.2f}s\n(n={gt_n})"
        ax_ttfd.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.03 * ax_ttfd.get_ylim()[1],
            note,
            ha="center",
            va="bottom",
            fontsize=7.8,
        )

    width = 0.26
    ax_scores.bar(x - width, recalls, width=width, label="Detection rate", color="#10b981")
    ax_scores.bar(x, precisions, width=width, label="Precision", color="#f59e0b")
    ax_scores.bar(x + width, map_vals, width=width, label="mAP@0.5", color="#3b82f6")
    ax_scores.set_title("Detection Quality vs Distance")
    ax_scores.set_ylabel("Score")
    ax_scores.set_xlabel("Distance band (m)")
    ax_scores.set_ylim(0.0, 1.18)
    ax_scores.set_xticks(x)
    ax_scores.set_xticklabels(labels, fontsize=8, rotation=20)
    ax_scores.grid(axis="y", linestyle="--", alpha=0.4)
    ax_scores.legend(loc="upper right", fontsize=8.5)
    for idx, item in enumerate(profile_bins):
        gt_n = int(item["gt_count"])
        tp_n = int(item["tp"])
        lbl = f"{tp_n}/{gt_n}" if gt_n > 0 else "0/0"
        top_y = max(recalls[idx], precisions[idx], map_vals[idx])
        ax_scores.text(
            x[idx],
            top_y + 0.025,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.8,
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




def render_split_view_frame(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
    timestamp_sec: float,
    crop_xyxy: tuple[int, int, int, int] = (390, 240, 690, 773),
    panel_size: tuple[int, int] = (540, 960),
    ref_width_m: float = 1.8,
    fov_deg: float = 78.0,
    size_mode: str = "width",
    min_size_px: float = 1.0,
) -> np.ndarray:
    ih, iw = image_bgr.shape[:2]
    panel_w, panel_h = int(panel_size[0]), int(panel_size[1])

    cx1 = max(0, min(iw - 2, int(crop_xyxy[0])))
    cy1 = max(0, min(ih - 2, int(crop_xyxy[1])))
    cx2 = max(cx1 + 2, min(iw, int(crop_xyxy[2])))
    cy2 = max(cy1 + 2, min(ih, int(crop_xyxy[3])))

    left = cv2.resize(image_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx_l = panel_w / float(iw)
    sy_l = panel_h / float(ih)
    cv2.rectangle(
        left,
        (int(round(cx1 * sx_l)), int(round(cy1 * sy_l))),
        (int(round(cx2 * sx_l)), int(round(cy2 * sy_l))),
        (220, 220, 220),
        1,
    )

    crop = image_bgr[cy1:cy2, cx1:cx2]
    right = cv2.resize(crop, (panel_w, panel_h), interpolation=cv2.INTER_CUBIC)
    sx_r = panel_w / float(cx2 - cx1)
    sy_r = panel_h / float(cy2 - cy1)

    near_cnt = 0
    far_cnt = 0
    for det in detections:
        dist_m = estimate_distance_m(
            (det.x1, det.y1, det.x2, det.y2),
            iw,
            ih,
            ref_width_m=ref_width_m,
            fov_deg=fov_deg,
            size_mode=size_mode,
            min_size_px=min_size_px,
        )
        is_far = dist_m >= 200.0
        if is_far:
            far_cnt += 1
            color = COLOR_FAR
        else:
            near_cnt += 1
            color = COLOR_NEAR

        left_box = (det.x1 * sx_l, det.y1 * sy_l, det.x2 * sx_l, det.y2 * sy_l)
        show_left_tag = (left_box[2] - left_box[0]) >= 14.0
        _draw_box_with_tag(
            left,
            left_box,
            color,
            f"{dist_m:.0f}m",
            header_offset=0,
            show_tag=show_left_tag,
        )

        if det.x2 > cx1 and det.x1 < cx2 and det.y2 > cy1 and det.y1 < cy2:
            right_box = (
                (det.x1 - cx1) * sx_r,
                (det.y1 - cy1) * sy_r,
                (det.x2 - cx1) * sx_r,
                (det.y2 - cy1) * sy_r,
            )
            _draw_box_with_tag(
                right,
                right_box,
                color,
                f"{dist_m:.0f}m {det.score:.2f}",
                header_offset=0,
                show_tag=True,
            )

    cv2.putText(left, "Full Scene (0-400m)", (10, panel_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(right, "Zoom 1.8x (Far Corridor)", (10, panel_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)

    divider = np.full((panel_h, 2, 3), 65, dtype=np.uint8)
    body = np.hstack([left, divider, right])
    canvas = cv2.copyMakeBorder(body, HEADER_HEIGHT_PX, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    header = (
        f"Tiny P2-P4 (418k params) | t={timestamp_sec:.2f}s | 0-200m: {near_cnt} | >=200m: {far_cnt} | "
        f"[Cyan <200m | Magenta >=200m]"
    )
    cv2.putText(canvas, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    if importlib.util.find_spec("imageio_ffmpeg") is not None:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    return None


def _video_meta(video_path: Path) -> tuple[int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 30.0
    try:
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        return n_frames, fps if fps > 0.0 else 30.0
    finally:
        cap.release()


def _transcode_h264(src: Path, dst: Path, ffmpeg_exe: str, crf: int) -> bool:
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src),
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(int(crf)),
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.returncode == 0 and dst.is_file() and dst.stat().st_size > 0


def _reencode_opencv(src: Path, dst: Path, scale: float, stride: int) -> tuple[int, float]:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video not found: {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0:
        fps = 30.0
    out_fps = max(1.0, fps / float(stride))
    writer: cv2.VideoWriter | None = None
    src_idx = 0
    out_frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if src_idx % stride == 0:
                if scale < 1.0:
                    ih, iw = frame.shape[:2]
                    tw = max(2, (int(round(iw * scale)) // 2) * 2)
                    th = max(2, (int(round(ih * scale)) // 2) * 2)
                    frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
                if writer is None:
                    fh, fw = frame.shape[:2]
                    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (fw, fh))
                    if not writer.isOpened():
                        raise RuntimeError(f"Failed to open video writer for {dst}")
                writer.write(frame)
                out_frames += 1
            src_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if out_frames == 0:
        raise RuntimeError(f"No frames written while reencoding {src}")
    return out_frames, out_fps


def compress_video_under_limit(
    video_path: str | Path,
    max_size_mb: float = 45.0,
    force_h264: bool = False,
) -> tuple[Path, int, float]:
    dst = Path(video_path)
    if not dst.is_file():
        raise FileNotFoundError(f"Video not found: {dst}")
    max_bytes = int(max_size_mb * 1024.0 * 1024.0)
    n_frames, fps = _video_meta(dst)
    if dst.stat().st_size <= max_bytes and not force_h264:
        return dst, n_frames, fps

    tmp = dst.with_name(f"{dst.stem}.tmp.mp4")
    try:
        ffmpeg_exe = _find_ffmpeg()
        if ffmpeg_exe is not None:
            for crf in (24, 28, 32):
                if _transcode_h264(dst, tmp, ffmpeg_exe, crf=crf) and tmp.stat().st_size <= max_bytes:
                    tmp.replace(dst)
                    out_frames, out_fps = _video_meta(dst)
                    return dst, out_frames, out_fps

        if dst.stat().st_size <= max_bytes:
            return dst, n_frames, fps

        base_stride = 2 if fps >= 20.0 else 1
        for scale, stride in ((0.75, base_stride), (0.60, base_stride), (0.50, base_stride + 1)):
            out_frames, out_fps = _reencode_opencv(dst, tmp, scale=scale, stride=stride)
            if tmp.is_file() and tmp.stat().st_size <= max_bytes:
                tmp.replace(dst)
                return dst, out_frames, out_fps

        raise RuntimeError(f"Could not compress {dst} under {max_size_mb:.2f} MB")
    finally:
        if tmp.is_file():
            tmp.unlink()


def render_split_view_video_file(
    video_path: str | Path,
    out_path: str | Path,
    predict_fn: Callable[[np.ndarray], Sequence[Detection]],
    crop_xyxy: tuple[int, int, int, int] = (390, 240, 690, 773),
    panel_size: tuple[int, int] = (540, 960),
    ref_width_m: float = 1.8,
    fov_deg: float = 78.0,
    size_mode: str = "width",
    min_size_px: float = 1.0,
    max_frames: int | None = None,
    progress_every: int = 100,
    max_size_mb: float | None = 45.0,
) -> tuple[Path, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video not found: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0:
        fps = 30.0

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None
    frame_idx = 0
    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, bgr = cap.read()
            if not ok:
                break
            dets = predict_fn(bgr)
            rendered = render_split_view_frame(
                bgr,
                dets,
                timestamp_sec=frame_idx / fps,
                crop_xyxy=crop_xyxy,
                panel_size=panel_size,
                ref_width_m=ref_width_m,
                fov_deg=fov_deg,
                size_mode=size_mode,
                min_size_px=min_size_px,
            )
            if writer is None:
                fh, fw = rendered.shape[:2]
                writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh))
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open video writer for {dst}")
            writer.write(rendered)
            frame_idx += 1
            if progress_every > 0 and frame_idx % progress_every == 0:
                print(f"rendered {frame_idx} frames ({frame_idx / fps:.1f}s)")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if max_size_mb is not None and dst.stat().st_size > int(max_size_mb * 1024.0 * 1024.0):
        return compress_video_under_limit(dst, max_size_mb=max_size_mb, force_h264=True)
    return dst, frame_idx, fps