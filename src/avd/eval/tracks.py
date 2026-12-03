import colorsys
import json
import math
from pathlib import Path
from typing import Any, Sequence
import cv2
import numpy as np
from avd.labeling.auto_label import compute_iou
from avd.model.train import parse_yolo_label_xyxy


def _track_color_bgr(track_id: int) -> tuple[int, int, int]:
    hue = ((track_id * 0.61803398875) % 1.0)
    r, g, b = colorsys.hsv_to_rgb(hue, 0.90, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))


def _shift_box_by_flow(
    flow: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    scale: float,
) -> tuple[float, float, float, float]:
    h_s, w_s = flow.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    sx1 = max(0, min(w_s - 1, int(math.floor(x1 * scale))))
    sy1 = max(0, min(h_s - 1, int(math.floor(y1 * scale))))
    sx2 = max(sx1 + 1, min(w_s, int(math.ceil(x2 * scale))))
    sy2 = max(sy1 + 1, min(h_s, int(math.ceil(y2 * scale))))
    patch = flow[sy1:sy2, sx1:sx2]
    if patch.size == 0:
        return box_xyxy
    dx = float(np.median(patch[..., 0])) / scale
    dy = float(np.median(patch[..., 1])) / scale
    return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


def _center_inside_frame(
    box_xyxy: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> bool:
    cx = 0.5 * (box_xyxy[0] + box_xyxy[2])
    cy = 0.5 * (box_xyxy[1] + box_xyxy[3])
    return 0.0 <= cx < float(img_w) and 0.0 <= cy < float(img_h)


def _match_tracks_to_gt(
    active_tracks: Sequence[dict[str, Any]],
    gt_boxes: Sequence[tuple[float, float, float, float]],
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    candidates: list[tuple[float, int, int]] = []
    for t_idx, track in enumerate(active_tracks):
        px1, py1, px2, py2 = track["box"]
        pw = max(1.0, px2 - px1)
        ph = max(1.0, py2 - py1)
        pcx = 0.5 * (px1 + px2)
        pcy = 0.5 * (py1 + py2)
        for g_idx, gbox in enumerate(gt_boxes):
            gx1, gy1, gx2, gy2 = gbox
            gw = max(1.0, gx2 - gx1)
            gh = max(1.0, gy2 - gy1)
            gcx = 0.5 * (gx1 + gx2)
            gcy = 0.5 * (gy1 + gy2)

            if min(pw, gw) / max(pw, gw) < 0.45 or min(ph, gh) / max(ph, gh) < 0.45:
                continue
            dx = abs(gcx - pcx)
            dy = abs(gcy - pcy)
            if dx > max(32.0, 2.2 * max(pw, gw)):
                continue
            dist = math.hypot(dx, dy)
            max_dist = max(48.0, 3.0 * max(pw, ph, gw, gh))
            if dist > max_dist:
                continue
            iou = compute_iou((px1, py1, px2, py2), gbox)
            cost = dist / max(gw, gh, 12.0) + 0.5 * (1.0 - iou)
            candidates.append((cost, t_idx, g_idx))

    candidates.sort(key=lambda item: item[0])
    used_tracks: set[int] = set()
    used_gts: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, t_idx, g_idx in candidates:
        if t_idx in used_tracks or g_idx in used_gts:
            continue
        used_tracks.add(t_idx)
        used_gts.add(g_idx)
        matches.append((t_idx, g_idx))

    unmatched_tracks = [i for i in range(len(active_tracks)) if i not in used_tracks]
    unmatched_gts = [i for i in range(len(gt_boxes)) if i not in used_gts]
    return matches, unmatched_tracks, unmatched_gts


def build_eval_gt_tracks(
    eval_manifest_path: str | Path,
    labels_clean_dir: str | Path,
    video_path: str | Path,
    out_json_path: str | Path,
    flow_scale: float = 0.5,
    max_missed_keyframes: int = 1,
) -> dict[str, Any]:
    with Path(eval_manifest_path).open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not records:
        raise ValueError("Eval manifest must not be empty")
    records = sorted(records, key=lambda r: (float(r["timestamp_sec"]), int(r["frame_idx"])))

    labels_root = Path(labels_clean_dir)
    keyframes: list[dict[str, Any]] = []
    for rec in records:
        img_path = Path(rec["image_path"])
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Eval frame not found: {img_path}")
        ih, iw = bgr.shape[:2]
        gt_boxes = parse_yolo_label_xyxy(labels_root / f"{img_path.stem}.txt", iw, ih)
        keyframes.append(
            {
                "frame_id": img_path.stem,
                "frame_idx": int(rec["frame_idx"]),
                "timestamp_sec": float(rec["timestamp_sec"]),
                "image_path": img_path.as_posix(),
                "img_w": iw,
                "img_h": ih,
                "gt_boxes": gt_boxes,
            }
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open eval video: {video_path}")

    def read_scaled_gray(frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if flow_scale == 1.0:
            return gray
        w_s = max(16, int(round(gray.shape[1] * flow_scale)))
        h_s = max(16, int(round(gray.shape[0] * flow_scale)))
        return cv2.resize(gray, (w_s, h_s), interpolation=cv2.INTER_AREA)

    next_track_id = 1
    active_tracks: list[dict[str, Any]] = []
    tracked_frames: list[dict[str, Any]] = []
    track_lengths: dict[int, int] = {}

    cur_video_idx = -1
    prev_gray: np.ndarray | None = None
    try:
        for kf_pos, kf in enumerate(keyframes):
            target_idx = kf["frame_idx"]
            while cur_video_idx < target_idx:
                ok, frame_bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Video ended early at frame {cur_video_idx + 1}, expected {target_idx}")
                cur_video_idx += 1
                gray = read_scaled_gray(frame_bgr)
                if prev_gray is not None and active_tracks:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray,
                        gray,
                        None,
                        0.5,
                        4,
                        15,
                        3,
                        5,
                        1.2,
                        0,
                    )
                    kept_tracks: list[dict[str, Any]] = []
                    for tr in active_tracks:
                        shifted = _shift_box_by_flow(flow, tr["box"], flow_scale)
                        if _center_inside_frame(shifted, kf["img_w"], kf["img_h"]):
                            kept_tracks.append({**tr, "box": shifted})
                    active_tracks = kept_tracks
                prev_gray = gray

            gt_boxes = kf["gt_boxes"]
            box_assignments: list[int] = [-1] * len(gt_boxes)
            if kf_pos == 0:
                active_tracks = []
                for g_idx, gbox in enumerate(gt_boxes):
                    tid = next_track_id
                    next_track_id += 1
                    box_assignments[g_idx] = tid
                    track_lengths[tid] = 1
                    active_tracks.append({"track_id": tid, "box": gbox, "missed": 0})
            else:
                matches, unmatched_tr, unmatched_gt = _match_tracks_to_gt(active_tracks, gt_boxes)
                next_active: list[dict[str, Any]] = []
                for t_idx, g_idx in matches:
                    tid = active_tracks[t_idx]["track_id"]
                    box_assignments[g_idx] = tid
                    track_lengths[tid] = track_lengths.get(tid, 0) + 1
                    next_active.append({"track_id": tid, "box": gt_boxes[g_idx], "missed": 0})
                for t_idx in unmatched_tr:
                    tr = active_tracks[t_idx]
                    missed = tr["missed"] + 1
                    if missed <= max_missed_keyframes:
                        next_active.append({**tr, "missed": missed})
                for g_idx in unmatched_gt:
                    tid = next_track_id
                    next_track_id += 1
                    box_assignments[g_idx] = tid
                    track_lengths[tid] = 1
                    next_active.append({"track_id": tid, "box": gt_boxes[g_idx], "missed": 0})
                active_tracks = next_active

            tracked_frames.append(
                {
                    "frame_id": kf["frame_id"],
                    "frame_idx": kf["frame_idx"],
                    "timestamp_sec": kf["timestamp_sec"],
                    "image_path": kf["image_path"],
                    "img_w": kf["img_w"],
                    "img_h": kf["img_h"],
                    "boxes": [
                        {
                            "box_idx": g_idx,
                            "track_id": box_assignments[g_idx],
                            "xyxy": [round(float(v), 2) for v in gbox],
                        }
                        for g_idx, gbox in enumerate(gt_boxes)
                    ],
                }
            )
    finally:
        cap.release()

    lengths = list(track_lengths.values())
    payload = {
        "video_path": Path(video_path).as_posix(),
        "num_frames": len(tracked_frames),
        "num_tracks": len(track_lengths),
        "total_boxes": sum(lengths),
        "single_frame_tracks": sum(1 for v in lengths if v == 1),
        "avg_track_frames": round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
        "frames": tracked_frames,
    }
    dst = Path(out_json_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def render_gt_tracks_preview(
    tracks_payload: dict[str, Any],
    out_video_path: str | Path,
    fps: float = 2.0,
) -> Path:
    dst = Path(out_video_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    header_h = 44
    writer: cv2.VideoWriter | None = None
    seen_ids: set[int] = set()
    try:
        for frame_rec in tracks_payload["frames"]:
            bgr = cv2.imread(frame_rec["image_path"])
            if bgr is None:
                raise FileNotFoundError(f"Frame not found: {frame_rec['image_path']}")
            canvas = cv2.copyMakeBorder(
                bgr,
                header_h,
                0,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(20, 20, 20),
            )
            h_img, w_img = canvas.shape[:2]
            for item in frame_rec["boxes"]:
                tid = int(item["track_id"])
                seen_ids.add(tid)
                x1, y1, x2, y2 = item["xyxy"]
                ix1 = max(0, min(w_img - 1, int(round(x1))))
                iy1 = max(0, min(h_img - 1, int(round(y1)) + header_h))
                ix2 = max(0, min(w_img - 1, int(round(x2))))
                iy2 = max(0, min(h_img - 1, int(round(y2)) + header_h))
                color = _track_color_bgr(tid)
                thickness = 1 if min(ix2 - ix1, iy2 - iy1) < 28 else 2
                cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), color, thickness)

                tag = f"#{tid}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.48
                (tw, th), baseline = cv2.getTextSize(tag, font, scale, 1)
                tx = max(0, min(w_img - tw - 4, ix1))
                ty = iy1 - 4 if iy1 - th - 6 >= header_h else min(h_img - 2, iy2 + th + 4)
                cv2.rectangle(canvas, (tx, ty - th - 2), (tx + tw + 4, ty + baseline), (15, 15, 15), -1)
                cv2.putText(canvas, tag, (tx + 2, ty), font, scale, color, 1, cv2.LINE_AA)

            header = (
                f"{frame_rec['frame_id']} | t={frame_rec['timestamp_sec']:.1f}s | "
                f"cars={len(frame_rec['boxes'])} | unique_IDs_so_far={len(seen_ids)}"
            )
            cv2.putText(canvas, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(
                    str(dst),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(fps),
                    (w_img, h_img),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open video writer: {dst}")
            writer.write(canvas)
    finally:
        if writer is not None:
            writer.release()
    return dst