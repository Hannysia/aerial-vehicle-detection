from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import zipfile
import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    subtype: str


@dataclass
class _TrackState:
    track_id: int
    bbox: tuple[float, float, float, float]
    velocity: tuple[float, float] = (0.0, 0.0)
    lost_frames: int = 0


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def rotate_image_bgr(image_bgr: np.ndarray, angle: int) -> np.ndarray:
    if angle == 0:
        return image_bgr
    if angle == 90:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rotation angle: {angle}")


def unrotate_xyxy(
    box_xyxy: tuple[float, float, float, float],
    angle: int,
    orig_w: int,
    orig_h: int,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box_xyxy
    if angle == 0:
        return (x1, y1, x2, y2)
    if angle == 90:
        return (y1, orig_h - x2, y2, orig_h - x1)
    if angle == 180:
        return (orig_w - x2, orig_h - y2, orig_w - x1, orig_h - y1)
    if angle == 270:
        return (orig_w - y2, x1, orig_w - y1, x2)
    raise ValueError(f"Unsupported rotation angle: {angle}")


def xyxy_to_yolo_line(
    box_xyxy: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    class_id: int = 0,
) -> str | None:
    if img_w <= 0 or img_h <= 0:
        raise ValueError("Image dimensions must be positive")
    x1, y1, x2, y2 = box_xyxy
    x1 = min(max(x1, 0.0), float(img_w))
    x2 = min(max(x2, 0.0), float(img_w))
    y1 = min(max(y1, 0.0), float(img_h))
    y2 = min(max(y2, 0.0), float(img_h))
    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        return None
    cx = (x1 + x2) / (2.0 * img_w)
    cy = (y1 + y2) / (2.0 * img_h)
    nw = w / img_w
    nh = h / img_h
    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def write_yolo_labels(
    path: Path,
    detections: list[Detection],
    img_w: int,
    img_h: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for det in detections:
        line = xyxy_to_yolo_line((det.x1, det.y1, det.x2, det.y2), img_w, img_h)
        if line is not None:
            lines.append(line)
    content = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(content, encoding="utf-8")


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _box_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def _shift_box(
    box: tuple[float, float, float, float],
    dx: float,
    dy: float,
) -> tuple[float, float, float, float]:
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


class SimpleTrackAssociator:
    def __init__(self, iou_threshold: float = 0.25, max_lost_frames: int = 10) -> None:
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self._next_id = 1
        self._tracks: list[_TrackState] = []

    def update(self, detections: list[Detection]) -> list[tuple[int, Detection]]:
        candidates: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(self._tracks):
            pred_box = _shift_box(track.bbox, track.velocity[0], track.velocity[1])
            pcx, pcy = _box_center(pred_box)
            for d_idx, det in enumerate(detections):
                det_box = (det.x1, det.y1, det.x2, det.y2)
                iou = compute_iou(pred_box, det_box)
                if iou >= self.iou_threshold:
                    candidates.append((1.0 + iou, t_idx, d_idx))
                    continue
                det_max = max(det.x2 - det.x1, det.y2 - det.y1)
                if det_max < 32.0:
                    dcx, dcy = _box_center(det_box)
                    dist = ((pcx - dcx) ** 2 + (pcy - dcy) ** 2) ** 0.5
                    max_dist = max(15.0, 1.5 * det_max)
                    if dist <= max_dist:
                        candidates.append((0.5 * (1.0 - dist / max_dist), t_idx, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        assignments: dict[int, int] = {}

        for _, t_idx, d_idx in candidates:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            assignments[d_idx] = t_idx

        results: list[tuple[int, Detection]] = []
        updated_tracks: list[_TrackState] = []

        for t_idx, track in enumerate(self._tracks):
            if t_idx in matched_tracks:
                continue
            track.lost_frames += 1
            if track.lost_frames <= self.max_lost_frames:
                track.bbox = _shift_box(track.bbox, track.velocity[0], track.velocity[1])
                updated_tracks.append(track)

        for d_idx, det in enumerate(detections):
            det_box = (det.x1, det.y1, det.x2, det.y2)
            if d_idx in assignments:
                track = self._tracks[assignments[d_idx]]
                old_cx, old_cy = _box_center(track.bbox)
                new_cx, new_cy = _box_center(det_box)
                vx = 0.5 * track.velocity[0] + 0.5 * (new_cx - old_cx)
                vy = 0.5 * track.velocity[1] + 0.5 * (new_cy - old_cy)
                track.bbox = det_box
                track.velocity = (vx, vy)
                track.lost_frames = 0
                updated_tracks.append(track)
                results.append((track.track_id, det))
            else:
                new_track = _TrackState(track_id=self._next_id, bbox=det_box)
                self._next_id += 1
                updated_tracks.append(new_track)
                results.append((new_track.track_id, det))

        self._tracks = updated_tracks
        return results


def format_mot_line(
    frame_id_1based: int,
    track_id: int,
    det: Detection,
    class_id: int = 1,
) -> str:
    w = max(0.0, det.x2 - det.x1)
    h = max(0.0, det.y2 - det.y1)
    return f"{frame_id_1based},{track_id},{det.x1:.2f},{det.y1:.2f},{w:.2f},{h:.2f},1,{class_id},1.0"


def export_cvat_yolo_zip(
    labels_dir: Path,
    image_names: list[str],
    out_zip: Path,
    class_name: str = "vehicle",
) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("obj.names", f"{class_name}\n")
        zf.writestr("obj.data", "classes = 1\nnames = obj.names\ntrain = train.txt\n")
        train_lines: list[str] = []
        for img_name in image_names:
            stem = Path(img_name).stem
            train_lines.append(f"obj_train_data/{Path(img_name).name}")
            label_path = labels_dir / f"{stem}.txt"
            txt = label_path.read_text(encoding="utf-8") if label_path.is_file() else ""
            zf.writestr(f"obj_train_data/{stem}.txt", txt)
        zf.writestr("train.txt", "\n".join(train_lines) + ("\n" if train_lines else ""))


def export_mot_bundle(
    mot_lines: list[str],
    out_dir: Path,
    out_zip: Path,
    class_name: str = "vehicle",
) -> None:
    gt_dir = out_dir / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_text = "\n".join(mot_lines) + ("\n" if mot_lines else "")
    labels_text = f"{class_name}\n"
    (gt_dir / "gt.txt").write_text(gt_text, encoding="utf-8")
    (gt_dir / "labels.txt").write_text(labels_text, encoding="utf-8")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("gt/gt.txt", gt_text)
        zf.writestr("gt/labels.txt", labels_text)


def merge_detections_nms(
    detections: list[Detection],
    iou_threshold: float = 0.45,
) -> list[Detection]:
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    for det in ordered:
        det_box = (det.x1, det.y1, det.x2, det.y2)
        if any(compute_iou(det_box, (k.x1, k.y1, k.x2, k.y2)) >= iou_threshold for k in kept):
            continue
        kept.append(det)
    return kept


def load_teacher_model(cfg: dict[str, Any]) -> Any:
    from ultralytics import YOLO

    return YOLO(cfg["model_path"])


def predict_vehicles_bgr(
    model: Any,
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
) -> list[Detection]:
    h, w = image_bgr.shape[:2]
    device = resolve_device(str(cfg.get("device", "auto")))
    use_half = device.startswith("cuda")
    conf = float(cfg["confidence_threshold"])
    scales = [int(s) for s in cfg["scales"]]
    rotations = [int(a) for a in cfg.get("rotations", [0])]
    vehicle_ids = {int(k): str(v) for k, v in cfg["coco_vehicle_ids"].items()}
    class_list = sorted(vehicle_ids.keys())

    shape_groups: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = {}
    for angle in rotations:
        rot_img = rotate_image_bgr(image_bgr, angle)
        shape_groups.setdefault(rot_img.shape[:2], []).append((angle, rot_img))

    all_dets: list[Detection] = []
    for sz in scales:
        for group in shape_groups.values():
            imgs = [img for _, img in group]
            results = model.predict(
                imgs,
                imgsz=sz,
                conf=conf,
                classes=class_list,
                device=device,
                half=use_half,
                verbose=False,
            )
            for (angle, _), res in zip(group, results):
                boxes = res.boxes
                if boxes is None or len(boxes) == 0:
                    continue
                for (x1, y1, x2, y2), sc, cid in zip(
                    boxes.xyxy.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    boxes.cls.int().cpu().tolist(),
                ):
                    if cid not in vehicle_ids:
                        continue
                    ux1, uy1, ux2, uy2 = unrotate_xyxy((x1, y1, x2, y2), angle, w, h)
                    if ux2 > ux1 and uy2 > uy1:
                        all_dets.append(
                            Detection(
                                x1=ux1,
                                y1=uy1,
                                x2=ux2,
                                y2=uy2,
                                score=float(sc),
                                subtype=vehicle_ids[cid],
                            )
                        )
    return merge_detections_nms(all_dets, iou_threshold=float(cfg.get("nms_iou", 0.45)))

def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _count_subtypes(detections: Iterable[Detection], counts: dict[str, int]) -> None:
    for det in detections:
        counts[det.subtype] = counts.get(det.subtype, 0) + 1


def auto_label_image_split(
    model: Any,
    split: str,
    manifest_path: Path,
    output_dir: Path,
    cfg: dict[str, Any],
    limit: int | None = None,
) -> dict[str, Any]:
    records = _read_json(manifest_path)
    if limit is not None:
        records = records[:limit]

    labels_dir = output_dir / split
    image_names: list[str] = []
    subtype_counts: dict[str, int] = {}
    total_boxes = 0

    for idx, rec in enumerate(records, start=1):
        img_path = Path(rec["image_path"])
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Image not found or unreadable: {img_path}")
        h, w = bgr.shape[:2]
        dets = predict_vehicles_bgr(model, bgr, cfg)
        write_yolo_labels(labels_dir / f"{img_path.stem}.txt", dets, w, h)
        image_names.append(img_path.name)
        total_boxes += len(dets)
        _count_subtypes(dets, subtype_counts)
        if idx % 25 == 0 or idx == len(records):
            print(f"[{split}] {idx}/{len(records)} frames | boxes={total_boxes}")

    export_cvat_yolo_zip(labels_dir, image_names, output_dir / f"cvat_{split}_yolo.zip")
    return {
        "split": split,
        "frames": len(records),
        "boxes": total_boxes,
        "subtypes": subtype_counts,
    }


def auto_label_eval_video(
    model: Any,
    eval_manifest_path: Path,
    output_dir: Path,
    cfg: dict[str, Any],
    limit: int | None = None,
) -> dict[str, Any]:
    eval_records = _read_json(eval_manifest_path)
    eval_by_frame = {int(r["frame_idx"]): Path(r["image_path"]).stem for r in eval_records}
    track_cfg = cfg["eval_tracking"]
    video_path = Path(track_cfg["video_path"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Eval video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open eval video: {video_path}")

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frames = total_video_frames if limit is None else min(total_video_frames, limit)
    tracker = SimpleTrackAssociator(
        iou_threshold=float(track_cfg["iou_threshold"]),
        max_lost_frames=int(track_cfg["max_lost_frames"]),
    )

    eval_labels_dir = output_dir / "eval"
    mot_lines: list[str] = []
    subtypes_payload: list[dict[str, Any]] = []
    subtype_counts: dict[str, int] = {}
    unique_tracks: set[int] = set()
    total_mot_boxes = 0
    total_2fps_boxes = 0
    frame_idx = 0

    try:
        while frame_idx < target_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            h, w = bgr.shape[:2]
            dets = predict_vehicles_bgr(model, bgr, cfg)
            tracked = tracker.update(dets)
            _count_subtypes(dets, subtype_counts)
            total_mot_boxes += len(tracked)

            frame_subtypes: list[dict[str, Any]] = []
            for track_id, det in tracked:
                unique_tracks.add(track_id)
                mot_lines.append(format_mot_line(frame_idx + 1, track_id, det))
                frame_subtypes.append(
                    {
                        "track_id": track_id,
                        "xyxy": [round(det.x1, 2), round(det.y1, 2), round(det.x2, 2), round(det.y2, 2)],
                        "score": round(det.score, 4),
                        "subtype": det.subtype,
                    }
                )
            subtypes_payload.append(
                {
                    "frame_idx": frame_idx,
                    "frame_id_1based": frame_idx + 1,
                    "detections": frame_subtypes,
                }
            )

            stem = eval_by_frame.get(frame_idx)
            if stem is not None:
                write_yolo_labels(eval_labels_dir / f"{stem}.txt", dets, w, h)
                total_2fps_boxes += len(dets)

            frame_idx += 1
            if frame_idx % 50 == 0 or frame_idx == target_frames:
                print(
                    f"[eval_video] {frame_idx}/{target_frames} frames | "
                    f"mot_boxes={total_mot_boxes} | tracks={len(unique_tracks)}"
                )
    finally:
        cap.release()

    export_mot_bundle(mot_lines, output_dir / "eval_mot", output_dir / "cvat_eval_mot.zip")
    _write_json(output_dir / "eval_subtypes.json", subtypes_payload)

    return {
        "split": "eval",
        "video_frames": frame_idx,
        "mot_boxes": total_mot_boxes,
        "unique_tracks": len(unique_tracks),
        "yolo_2fps_boxes": total_2fps_boxes,
        "subtypes": subtype_counts,
    }


def run_auto_labeling(
    cfg: dict[str, Any],
    splits: list[str],
    limit: int | None = None,
) -> dict[str, Any]:
    model = load_teacher_model(cfg)
    output_dir = Path(cfg["output_dir"])
    manifests = cfg["manifests"]
    summary: dict[str, Any] = {}

    for split in splits:
        if split in ("train", "val"):
            summary[split] = auto_label_image_split(
                model=model,
                split=split,
                manifest_path=Path(manifests[split]),
                output_dir=output_dir,
                cfg=cfg,
                limit=limit,
            )
        elif split == "eval":
            summary[split] = auto_label_eval_video(
                model=model,
                eval_manifest_path=Path(manifests["eval"]),
                output_dir=output_dir,
                cfg=cfg,
                limit=limit,
            )
        else:
            raise ValueError(f"Unsupported split: {split}")

    _write_json(output_dir / "auto_label_summary.json", summary)
    return summary