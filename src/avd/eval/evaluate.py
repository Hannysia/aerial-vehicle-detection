import json
from pathlib import Path
from typing import Any
import cv2
from avd.eval.distance import parse_distance_bands
from avd.eval.metrics import FrameEvalSample, evaluate_eval_predictions
from avd.eval.visualize import (
    plot_distance_profile,
    render_eval_frame,
    render_eval_video,
    select_sample_frame_indices,
)
from avd.model.architecture import MAX_PARAMS, count_parameters
from avd.model.infer import load_trained_model, predict_boxes
from avd.model.train import parse_yolo_label_xyxy


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_evaluation(
    cfg: dict[str, Any],
    conf_override: float | None = None,
) -> dict[str, Any]:
    if conf_override is not None:
        conf_threshold = float(conf_override)
    else:
        cal = _read_json(Path(cfg["calibration_path"]))
        conf_threshold = float(cal["best_threshold"])

    max_params = int(cfg.get("max_params", MAX_PARAMS))
    model = load_trained_model(cfg["weights_path"], max_params=max_params)
    param_count = count_parameters(model)

    eval_records = _read_json(Path(cfg["eval_manifest"]))
    if not eval_records:
        raise ValueError("Eval manifest must not be empty")
    eval_records = sorted(eval_records, key=lambda r: (float(r["timestamp_sec"]), int(r.get("frame_idx", 0))))

    tracks_by_frame: dict[str, list[int]] | None = None
    tracks_path_raw = cfg.get("tracks_path")
    if tracks_path_raw and Path(tracks_path_raw).is_file():
        tracks_payload = _read_json(Path(tracks_path_raw))
        tracks_by_frame = {
            str(fr["frame_id"]): [int(item["track_id"]) for item in fr["boxes"]]
            for fr in tracks_payload["frames"]
        }

    imgsz = int(cfg["imgsz"])
    nms_iou = float(cfg["nms_iou"])
    max_det = int(cfg["max_det"])
    device = str(cfg.get("device", "auto"))
    map_conf_floor = float(cfg.get("map_conf_floor", 0.01))
    infer_conf = min(conf_threshold, map_conf_floor)

    labels_dir = Path(cfg["labels_clean_dir"])
    samples: list[FrameEvalSample] = []
    image_paths: list[Path] = []
    for rec in eval_records:
        img_path = Path(rec["image_path"])
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Eval image not found: {img_path}")
        ih, iw = bgr.shape[:2]
        gt_boxes = parse_yolo_label_xyxy(labels_dir / f"{img_path.stem}.txt", iw, ih)
        frame_track_ids = tracks_by_frame.get(img_path.stem) if tracks_by_frame is not None else None
        if frame_track_ids is not None and len(frame_track_ids) != len(gt_boxes):
            raise ValueError(
                f"Track count ({len(frame_track_ids)}) does not match GT boxes ({len(gt_boxes)}) for {img_path.stem}"
            )
        preds = predict_boxes(
            model,
            bgr,
            imgsz=imgsz,
            conf=infer_conf,
            iou=nms_iou,
            max_det=max_det,
            device=device,
        )
        samples.append(
            FrameEvalSample(
                frame_id=img_path.stem,
                timestamp_sec=float(rec["timestamp_sec"]),
                img_w=iw,
                img_h=ih,
                gt_boxes=gt_boxes,
                predictions=preds,
                gt_track_ids=frame_track_ids,
            )
        )
        image_paths.append(img_path)

    pin = cfg["pinhole"]
    met = cfg["metrics"]
    out_cfg = cfg["outputs"]
    ref_width_m = float(pin["ref_width_m"])
    fov_deg = float(pin["fov_deg"])
    size_mode = str(pin.get("size_mode", "width"))
    min_size_px = float(pin.get("min_size_px", 1.0))
    iou_match = float(met["iou_match"])
    clip_duration_sec = met.get("clip_duration_sec")

    distance_bands = parse_distance_bands(met["distance_bands"])
    profile_bins = parse_distance_bands(met["profile_bins_m"])

    metrics_report = evaluate_eval_predictions(
        samples=samples,
        distance_bands=distance_bands,
        profile_bins=profile_bins,
        conf_threshold=conf_threshold,
        iou_threshold=iou_match,
        ref_width_m=ref_width_m,
        fov_deg=fov_deg,
        size_mode=size_mode,
        min_size_px=min_size_px,
        clip_duration_sec=float(clip_duration_sec) if clip_duration_sec is not None else None,
        map_conf_floor=map_conf_floor,
    )

    profile_plot_path = plot_distance_profile(metrics_report["profile_50m"], out_cfg["profile_plot"])

    frames_dir = Path(out_cfg["frames_dir"])
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_file in frames_dir.glob("*.jpg"):
        old_file.unlink()
    sample_indices = select_sample_frame_indices(
        samples,
        num_frames=int(out_cfg.get("num_sample_frames", 6)),
        ref_width_m=ref_width_m,
        fov_deg=fov_deg,
        size_mode=size_mode,
        min_size_px=min_size_px,
    )
    saved_frames: list[str] = []
    for idx in sample_indices:
        img_path = image_paths[idx]
        sample = samples[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Eval image not found: {img_path}")
        rendered = render_eval_frame(
            bgr,
            sample,
            conf_threshold=conf_threshold,
            iou_threshold=iou_match,
            ref_width_m=ref_width_m,
            fov_deg=fov_deg,
            size_mode=size_mode,
            min_size_px=min_size_px,
        )
        dst_frame = frames_dir / f"{sample.frame_id}_eval.jpg"
        cv2.imwrite(str(dst_frame), rendered)
        saved_frames.append(dst_frame.as_posix())

    video_path = render_eval_video(
        image_paths=image_paths,
        samples=samples,
        out_path=out_cfg["video_path"],
        conf_threshold=conf_threshold,
        fps=float(out_cfg.get("video_fps", 2.0)),
        iou_threshold=iou_match,
        ref_width_m=ref_width_m,
        fov_deg=fov_deg,
        size_mode=size_mode,
        min_size_px=min_size_px,
    )

    report = {
        "weights_path": str(cfg["weights_path"]),
        "param_count": param_count,
        "calibration_path": str(cfg["calibration_path"]),
        "tracks_path": Path(tracks_path_raw).as_posix() if tracks_by_frame is not None else None,
        "eval_frames": len(samples),
        "imgsz": imgsz,
        "nms_iou": nms_iou,
        "pinhole": {
            "ref_width_m": ref_width_m,
            "fov_deg": fov_deg,
            "size_mode": size_mode,
            "min_size_px": min_size_px,
        },
        **metrics_report,
        "artifacts": {
            "report_json": Path(out_cfg["report_json"]).as_posix(),
            "profile_plot": profile_plot_path.as_posix(),
            "sample_frames": saved_frames,
            "video_path": video_path.as_posix(),
        },
    }
    _write_json(Path(out_cfg["report_json"]), report)
    return report