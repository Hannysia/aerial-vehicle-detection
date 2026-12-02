from pathlib import Path
from typing import Any
import numpy as np
from avd.labeling.auto_label import Detection, resolve_device
from avd.model.architecture import MAX_PARAMS, assert_parameter_budget


def load_trained_model(
    weights_path: str | Path,
    max_params: int = MAX_PARAMS,
) -> Any:
    from ultralytics import YOLO

    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model weights not found: {path}")
    yolo = YOLO(str(path), task="detect")
    assert_parameter_budget(yolo, max_params=max_params)
    return yolo


def predict_boxes(
    model: Any,
    image_bgr: np.ndarray,
    imgsz: int = 1280,
    conf: float = 0.25,
    iou: float = 0.45,
    max_det: int = 300,
    device: str = "auto",
) -> list[Detection]:
    resolved_device = resolve_device(device)
    results = model.predict(
        image_bgr,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=resolved_device,
        verbose=False,
    )
    if not results:
        return []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return []
    out: list[Detection] = []
    for (x1, y1, x2, y2), sc in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
        if x2 > x1 and y2 > y1:
            out.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    score=float(sc),
                    subtype="vehicle",
                )
            )
    return out