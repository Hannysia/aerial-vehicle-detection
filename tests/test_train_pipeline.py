import json
from pathlib import Path
import numpy as np
import pytest
import yaml
from ultralytics import YOLO
from avd.labeling.auto_label import Detection
from avd.model.train import (
    calibrate_confidence_threshold,
    copy_training_artifacts,
    evaluate_boxes_at_threshold,
    parse_yolo_label_xyxy,
    prepare_yolo_dataset,
)


def _write_dummy_jpeg(path: Path, w: int = 64, h: int = 64) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((h, w, 3), dtype=np.uint8))


def test_prepare_yolo_dataset_isolates_train_and_val(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    labels_dir = tmp_path / "labels_clean"
    tr_img = frames_dir / "train" / "train_a_000000.jpg"
    va_img = frames_dir / "val" / "train_c_000000.jpg"
    _write_dummy_jpeg(tr_img)
    _write_dummy_jpeg(va_img)
    (labels_dir / "train").mkdir(parents=True, exist_ok=True)
    (labels_dir / "val").mkdir(parents=True, exist_ok=True)
    (labels_dir / "train" / "train_a_000000.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    tr_manifest = tmp_path / "train.json"
    va_manifest = tmp_path / "val.json"
    tr_manifest.write_text(json.dumps([{"clip_id": "train_a", "role": "train", "image_path": tr_img.as_posix()}]))
    va_manifest.write_text(json.dumps([{"clip_id": "train_c", "role": "val", "image_path": va_img.as_posix()}]))

    out_yaml = prepare_yolo_dataset(tr_manifest, va_manifest, labels_dir, tmp_path / "yolo_ds")
    parsed = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert parsed["nc"] == 1
    assert parsed["names"] == {0: "vehicle"}
    assert (tmp_path / "yolo_ds/labels/train/train_a_000000.txt").read_text(encoding="utf-8") == "0 0.5 0.5 0.2 0.2\n"
    assert (tmp_path / "yolo_ds/labels/val/train_c_000000.txt").read_text(encoding="utf-8") == ""

    bad_val = tmp_path / "bad_val.json"
    bad_val.write_text(json.dumps([{"clip_id": "train_a", "role": "val", "image_path": va_img.as_posix()}]))
    with pytest.raises(AssertionError):
        prepare_yolo_dataset(tr_manifest, bad_val, labels_dir, tmp_path / "yolo_ds_bad")


def test_parse_yolo_label_xyxy_clamps_coordinates(tmp_path: Path) -> None:
    lbl = tmp_path / "box.txt"
    lbl.write_text("0 0.5 0.5 0.5 0.5\n0 0.0 0.0 0.2 0.2\n", encoding="utf-8")
    boxes = parse_yolo_label_xyxy(lbl, img_w=100, img_h=200)
    assert boxes == [(25.0, 50.0, 75.0, 150.0), (0.0, 0.0, 10.0, 20.0)]


def test_calibrate_confidence_threshold_selects_highest_val_f1() -> None:
    gt = [[(10.0, 10.0, 30.0, 30.0)], [(50.0, 50.0, 70.0, 70.0)]]
    preds = [
        [
            Detection(10.0, 10.0, 30.0, 30.0, 0.80, "vehicle"),
            Detection(80.0, 80.0, 90.0, 90.0, 0.25, "vehicle"),
        ],
        [
            Detection(50.0, 50.0, 70.0, 70.0, 0.55, "vehicle"),
        ],
    ]
    low = evaluate_boxes_at_threshold(gt, preds, conf_threshold=0.20, iou_threshold=0.50)
    assert low == {"threshold": 0.2, "tp": 2, "fp": 1, "fn": 0, "precision": 0.6667, "recall": 1.0, "f1": 0.8}

    cal = calibrate_confidence_threshold(gt, preds, thresholds=[0.20, 0.40, 0.70], iou_threshold=0.50)
    assert cal["best_threshold"] == 0.40
    assert cal["best_metrics"]["f1"] == 1.0


def test_copy_training_artifacts_copies_plots_and_checks_budget(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "weights").mkdir(parents=True)
    yolo = YOLO("configs/model_tiny.yaml", task="detect", verbose=False)
    yolo.save(run_dir / "weights" / "best.pt")
    (run_dir / "results.csv").write_text("epoch,metrics/mAP50(B)\n1,0.5\n", encoding="utf-8")
    (run_dir / "results.png").write_bytes(b"png")

    res = copy_training_artifacts(run_dir, tmp_path / "weights/best.pt", tmp_path / "reports")
    assert res["param_count"] == 418155
    assert (tmp_path / "weights/best.pt").is_file()
    assert (tmp_path / "reports/results.csv").is_file()
    assert (tmp_path / "reports/results.png").is_file()