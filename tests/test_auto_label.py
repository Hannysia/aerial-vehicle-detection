from pathlib import Path
from types import SimpleNamespace
import zipfile
from avd.labeling.auto_label import (
    Detection,
    SimpleTrackAssociator,
    export_cvat_yolo_zip,
    export_mot_bundle,
    filter_vehicle_predictions,
    format_mot_line,
    resolve_slice_size,
    write_yolo_labels,
    xyxy_to_yolo_line,
)


def _mock_pred(cat_id: int, xyxy: tuple[float, float, float, float], score: float = 0.8) -> SimpleNamespace:
    return SimpleNamespace(
        category=SimpleNamespace(id=cat_id),
        bbox=SimpleNamespace(to_xyxy=lambda: list(xyxy)),
        score=SimpleNamespace(value=score),
    )


def test_resolve_slice_size_adapts_to_resolution() -> None:
    rules = [{"min_dim": 3000, "slice_size": 1280}, {"min_dim": 0, "slice_size": 640}]
    assert resolve_slice_size(3840, 2160, rules) == 1280
    assert resolve_slice_size(1920, 1080, rules) == 640
    assert resolve_slice_size(1080, 1920, rules) == 640


def test_filter_vehicle_predictions_keeps_only_coco_vehicles() -> None:
    vehicle_ids = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    preds = [
        _mock_pred(0, (10, 10, 30, 50), 0.9),
        _mock_pred(1, (20, 20, 40, 50), 0.8),
        _mock_pred(2, (100, 100, 150, 140), 0.85),
        _mock_pred(7, (200, 200, 280, 260), 0.75),
    ]
    filtered = filter_vehicle_predictions(preds, vehicle_ids)
    assert len(filtered) == 2
    assert [d.subtype for d in filtered] == ["car", "truck"]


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