from pathlib import Path
from types import SimpleNamespace
import zipfile
import numpy as np
import pytest
import torch
from avd.labeling.auto_label import (
    Detection,
    SimpleTrackAssociator,
    export_cvat_yolo_zip,
    export_mot_bundle,
    format_mot_line,
    merge_detections_nms,
    predict_vehicles_bgr,
    rotate_image_bgr,
    unrotate_xyxy,
    write_yolo_labels,
    xyxy_to_yolo_line,
)


def test_unrotate_xyxy_matches_opencv_rotations() -> None:
    orig_h, orig_w = 108, 192
    img = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    img[10:50, 90:106] = 255
    for angle in (0, 90, 180, 270):
        rot = rotate_image_bgr(img, angle)
        ys, xs = np.where(rot[:, :, 0] > 0)
        box_rot = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        ux1, uy1, ux2, uy2 = unrotate_xyxy(box_rot, angle, orig_w, orig_h)
        assert (ux1, uy1, ux2, uy2) == pytest.approx((90.0, 10.0, 106.0, 50.0))


def test_merge_detections_nms_suppresses_duplicates() -> None:
    dets = [
        Detection(100, 100, 120, 140, 0.9, "car"),
        Detection(101, 101, 119, 139, 0.4, "car"),
        Detection(200, 200, 220, 240, 0.7, "truck"),
    ]
    merged = merge_detections_nms(dets, iou_threshold=0.45)
    assert len(merged) == 2
    assert [d.score for d in merged] == [0.9, 0.7]


def test_predict_vehicles_bgr_batches_rotations_and_merges() -> None:
    calls: list[tuple[int, int]] = []

    class FakeBoxes:
        def __init__(self, xyxy: list[list[float]], conf: list[float], cls_ids: list[int]) -> None:
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.conf = torch.tensor(conf, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)

        def __len__(self) -> int:
            return len(self.conf)

    class FakeModel:
        def predict(self, imgs, imgsz, **kwargs):
            calls.append((len(imgs), imgsz))
            out = []
            for idx in range(len(imgs)):
                if len(imgs) == 1 and imgsz == 1280:
                    out.append(SimpleNamespace(boxes=FakeBoxes([[10, 20, 50, 60]], [0.9], [2])))
                elif len(imgs) == 2 and idx == 0 and imgsz == 1280:
                    out.append(SimpleNamespace(boxes=FakeBoxes([[40, 10, 80, 50]], [0.5], [2])))
                else:
                    out.append(SimpleNamespace(boxes=FakeBoxes([], [], [])))
            return out

    cfg = {
        "device": "cpu",
        "confidence_threshold": 0.18,
        "scales": [1280, 3840],
        "rotations": [0, 90, 270],
        "nms_iou": 0.45,
        "coco_vehicle_ids": {2: "car", 7: "truck"},
    }
    dets = predict_vehicles_bgr(FakeModel(), np.zeros((100, 200, 3), dtype=np.uint8), cfg)
    assert calls == [(1, 1280), (2, 1280), (1, 3840), (2, 3840)]
    assert len(dets) == 1
    assert (dets[0].x1, dets[0].y1, dets[0].x2, dets[0].y2) == pytest.approx((10.0, 20.0, 50.0, 60.0))


def test_xyxy_to_yolo_line_normalizes_and_clamps() -> None:
    line = xyxy_to_yolo_line((-10.0, 50.0, 110.0, 150.0), img_w=200, img_h=200)
    assert line == "0 0.275000 0.500000 0.550000 0.500000"
    assert xyxy_to_yolo_line((50.0, 50.0, 40.0, 80.0), img_w=200, img_h=200) is None


def test_simple_track_associator_persists_id_across_frames_and_brief_loss() -> None:
    tracker = SimpleTrackAssociator(iou_threshold=0.25, max_lost_frames=3)
    det_a1 = Detection(100, 100, 140, 140, 0.9, "car")
    det_b1 = Detection(300, 300, 350, 360, 0.9, "truck")
    res1 = tracker.update([det_a1, det_b1])
    id_a, id_b = res1[0][0], res1[1][0]
    assert id_a != id_b

    res2 = tracker.update([Detection(302, 305, 352, 365, 0.9, "truck")])
    assert res2[0][0] == id_b

    res3 = tracker.update(
        [
            Detection(104, 106, 144, 146, 0.9, "car"),
            Detection(304, 310, 354, 370, 0.9, "truck"),
        ]
    )
    assert [tid for tid, _ in res3] == [id_a, id_b]


def test_mot_and_cvat_exports(tmp_path: Path) -> None:
    labels_dir = tmp_path / "train"
    det = Detection(10, 20, 50, 60, 0.9, "car")
    write_yolo_labels(labels_dir / "img1.txt", [det], 100, 100)

    yolo_zip = tmp_path / "cvat_train_yolo.zip"
    export_cvat_yolo_zip(labels_dir, ["img1.jpg", "img2.jpg"], yolo_zip)
    with zipfile.ZipFile(yolo_zip) as zf:
        names = set(zf.namelist())
        assert {"obj.names", "obj.data", "train.txt", "obj_train_data/img1.txt", "obj_train_data/img2.txt"} <= names
        assert zf.read("obj.names").decode().strip() == "vehicle"

    mot_line = format_mot_line(1, 3, det)
    assert mot_line == "1,3,10.00,20.00,40.00,40.00,1,1,1.0"
    mot_zip = tmp_path / "cvat_eval_mot.zip"
    export_mot_bundle([mot_line], tmp_path / "eval_mot", mot_zip)
    with zipfile.ZipFile(mot_zip) as zf:
        assert {"gt/gt.txt", "gt/labels.txt"} <= set(zf.namelist())