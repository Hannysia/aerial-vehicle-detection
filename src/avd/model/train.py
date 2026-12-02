import json
from pathlib import Path
import shutil
from typing import Any
import cv2
import yaml
from avd.data.extract_frames import assert_no_eval_leakage
from avd.labeling.auto_label import Detection, compute_iou
from avd.model.architecture import MAX_PARAMS, assert_parameter_budget, build_student_model, count_parameters
from avd.model.infer import load_trained_model, predict_boxes

ARTIFACT_NAMES = (
    "results.csv",
    "results.png",
    "PR_curve.png",
    "F1_curve.png",
    "P_curve.png",
    "R_curve.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "args.yaml",
    "val_batch0_labels.jpg",
    "val_batch0_pred.jpg",
)


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_yolo_label_xyxy(
    label_path: Path,
    img_w: int,
    img_h: int,
) -> list[tuple[float, float, float, float]]:
    if not label_path.is_file():
        return []
    boxes: list[tuple[float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, nw, nh = map(float, parts[1:5])
        x1 = max(0.0, min(float(img_w), (cx - nw / 2.0) * img_w))
        y1 = max(0.0, min(float(img_h), (cy - nh / 2.0) * img_h))
        x2 = max(0.0, min(float(img_w), (cx + nw / 2.0) * img_w))
        y2 = max(0.0, min(float(img_h), (cy + nh / 2.0) * img_h))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def prepare_yolo_dataset(
    train_manifest_path: str | Path,
    val_manifest_path: str | Path,
    labels_clean_dir: str | Path,
    out_dir: str | Path,
) -> Path:
    train_records = _read_json(Path(train_manifest_path))
    val_records = _read_json(Path(val_manifest_path))
    assert_no_eval_leakage(train_records, val_records, [])

    labels_root = Path(labels_clean_dir)
    dataset_root = Path(out_dir)
    if dataset_root.exists():
        shutil.rmtree(dataset_root)

    for split, records in (("train", train_records), ("val", val_records)):
        img_out_dir = dataset_root / "images" / split
        lbl_out_dir = dataset_root / "labels" / split
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)
        for rec in records:
            src_img = Path(rec["image_path"])
            if not src_img.is_file():
                raise FileNotFoundError(f"Training image not found: {src_img}")
            shutil.copy2(src_img, img_out_dir / src_img.name)
            src_lbl = labels_root / split / f"{src_img.stem}.txt"
            dst_lbl = lbl_out_dir / f"{src_img.stem}.txt"
            if src_lbl.is_file():
                shutil.copy2(src_lbl, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")

    dataset_yaml = dataset_root / "dataset.yaml"
    payload = {
        "path": dataset_root.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": {0: "vehicle"},
    }
    with dataset_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return dataset_yaml


def evaluate_boxes_at_threshold(
    gt_per_image: list[list[tuple[float, float, float, float]]],
    preds_per_image: list[list[Detection]],
    conf_threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, float]:
    tp = 0
    fp = 0
    fn = 0
    for gt_boxes, dets in zip(gt_per_image, preds_per_image):
        filtered = sorted((d for d in dets if d.score >= conf_threshold), key=lambda d: d.score, reverse=True)
        matched_gt: set[int] = set()
        for det in filtered:
            det_box = (det.x1, det.y1, det.x2, det.y2)
            best_iou = 0.0
            best_idx = -1
            for idx, gt_box in enumerate(gt_boxes):
                if idx in matched_gt:
                    continue
                iou = compute_iou(det_box, gt_box)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                matched_gt.add(best_idx)
                tp += 1
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "threshold": float(conf_threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def calibrate_confidence_threshold(
    gt_per_image: list[list[tuple[float, float, float, float]]],
    preds_per_image: list[list[Detection]],
    thresholds: list[float],
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    if not thresholds:
        raise ValueError("Thresholds list must not be empty")
    sweep = [
        evaluate_boxes_at_threshold(gt_per_image, preds_per_image, t, iou_threshold=iou_threshold)
        for t in thresholds
    ]
    best = max(sweep, key=lambda item: (item["f1"], item["precision"], -item["threshold"]))
    return {
        "best_threshold": best["threshold"],
        "best_metrics": best,
        "sweep": sweep,
    }


def copy_training_artifacts(
    run_dir: str | Path,
    weights_out: str | Path,
    reports_dir: str | Path,
    max_params: int = MAX_PARAMS,
) -> dict[str, Any]:
    src_run = Path(run_dir)
    best_src = src_run / "weights" / "best.pt"
    if not best_src.is_file():
        best_src = src_run / "weights" / "last.pt"
    if not best_src.is_file():
        raise FileNotFoundError(f"No trained checkpoint found in {src_run / 'weights'}")

    dst_weights = Path(weights_out)
    dst_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, dst_weights)
    trained_yolo = load_trained_model(dst_weights, max_params=max_params)
    param_count = count_parameters(trained_yolo)

    dst_reports = Path(reports_dir)
    dst_reports.mkdir(parents=True, exist_ok=True)
    copied_reports: list[str] = []
    for name in ARTIFACT_NAMES:
        src_file = src_run / name
        if src_file.is_file():
            dst_file = dst_reports / name
            shutil.copy2(src_file, dst_file)
            copied_reports.append(dst_file.as_posix())

    return {
        "weights_path": dst_weights.as_posix(),
        "param_count": param_count,
        "copied_reports": copied_reports,
    }


def run_training(
    cfg: dict[str, Any],
    project_dir_override: str | None = None,
    name_override: str | None = None,
    resume_checkpoint: str | None = None,
) -> dict[str, Any]:
    from ultralytics import YOLO
    from avd.labeling.auto_label import resolve_device

    dataset_yaml = prepare_yolo_dataset(
        train_manifest_path=cfg["train_manifest"],
        val_manifest_path=cfg["val_manifest"],
        labels_clean_dir=cfg["labels_clean_dir"],
        out_dir=cfg["dataset_dir"],
    )

    max_params = int(cfg.get("max_params", MAX_PARAMS))
    project_dir = project_dir_override or str(cfg["project_dir"])
    run_name = name_override or str(cfg["run_name"])
    device = resolve_device(str(cfg.get("device", "auto")))

    if resume_checkpoint:
        model = YOLO(resume_checkpoint, task="detect")
        assert_parameter_budget(model, max_params=max_params)
        model.train(resume=True, device=device)
    else:
        model, _ = build_student_model(
            model_cfg_path=cfg["model_cfg"],
            pretrained_weights=cfg.get("pretrained_weights"),
            max_params=max_params,
            verbose=True,
        )
        model.train(
            data=str(dataset_yaml),
            imgsz=int(cfg["imgsz"]),
            epochs=int(cfg["epochs"]),
            patience=int(cfg["patience"]),
            batch=int(cfg["batch"]),
            nbs=int(cfg.get("nbs", 16)),
            save_period=int(cfg.get("save_period", -1)),
            workers=int(cfg.get("workers", 4)),
            device=device,
            project=project_dir,
            name=run_name,
            exist_ok=bool(cfg.get("exist_ok", True)),
            seed=int(cfg.get("seed", 42)),
            deterministic=bool(cfg.get("deterministic", True)),
            single_cls=bool(cfg.get("single_cls", True)),
            cache=cfg.get("cache", False),
            amp=bool(cfg.get("amp", True)),
            plots=bool(cfg.get("plots", True)),
            optimizer=str(cfg["optimizer"]),
            lr0=float(cfg["lr0"]),
            lrf=float(cfg["lrf"]),
            weight_decay=float(cfg["weight_decay"]),
            cos_lr=bool(cfg["cos_lr"]),
            warmup_epochs=float(cfg["warmup_epochs"]),
            hsv_h=float(cfg["hsv_h"]),
            hsv_s=float(cfg["hsv_s"]),
            hsv_v=float(cfg["hsv_v"]),
            degrees=float(cfg["degrees"]),
            translate=float(cfg["translate"]),
            scale=float(cfg["scale"]),
            shear=float(cfg["shear"]),
            perspective=float(cfg["perspective"]),
            flipud=float(cfg["flipud"]),
            fliplr=float(cfg["fliplr"]),
            mosaic=float(cfg["mosaic"]),
            mixup=float(cfg["mixup"]),
            close_mosaic=int(cfg["close_mosaic"]),
        )

    run_dir = Path(model.trainer.save_dir)
    artifacts = copy_training_artifacts(
        run_dir=run_dir,
        weights_out=cfg["weights_out"],
        reports_dir=cfg["reports_dir"],
        max_params=max_params,
    )

    val_records = _read_json(Path(cfg["val_manifest"]))
    cal_cfg = cfg["calibration"]
    thresholds = [float(t) for t in cal_cfg["thresholds"]]
    min_conf = min(thresholds)
    calibrated_model = load_trained_model(artifacts["weights_path"], max_params=max_params)

    gt_per_image: list[list[tuple[float, float, float, float]]] = []
    preds_per_image: list[list[Detection]] = []
    for rec in val_records:
        img_path = Path(rec["image_path"])
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Validation image not found: {img_path}")
        ih, iw = bgr.shape[:2]
        lbl_path = Path(cfg["labels_clean_dir"]) / "val" / f"{img_path.stem}.txt"
        gt_per_image.append(parse_yolo_label_xyxy(lbl_path, iw, ih))
        preds_per_image.append(
            predict_boxes(
                calibrated_model,
                bgr,
                imgsz=int(cfg["imgsz"]),
                conf=min_conf,
                iou=float(cal_cfg["nms_iou"]),
                max_det=int(cal_cfg["max_det"]),
                device=device,
            )
        )

    calibration = calibrate_confidence_threshold(
        gt_per_image=gt_per_image,
        preds_per_image=preds_per_image,
        thresholds=thresholds,
        iou_threshold=float(cal_cfg["iou_match"]),
    )
    summary = {
        "run_dir": run_dir.as_posix(),
        "weights_path": artifacts["weights_path"],
        "param_count": artifacts["param_count"],
        "imgsz": int(cfg["imgsz"]),
        "nms_iou": float(cal_cfg["nms_iou"]),
        "val_frames": len(val_records),
        **calibration,
    }
    _write_json(Path(cfg["calibration_out"]), summary)
    return summary