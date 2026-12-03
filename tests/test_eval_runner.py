import json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
import avd.eval.evaluate as eval_mod
from avd.eval.distance import parse_distance_bands
from avd.eval.evaluate import run_evaluation
from avd.eval.metrics import FrameEvalSample, evaluate_eval_predictions
import avd.eval.visualize as vis_mod
from avd.eval.visualize import (
    HEADER_HEIGHT_PX,
    compress_video_under_limit,
    plot_distance_profile,
    render_eval_frame,
    render_eval_video,
    render_split_view_video_file,
    select_sample_frame_indices,
)
from avd.labeling.auto_label import Detection


def test_visualize_outputs_plot_frames_and_video(tmp_path: Path) -> None:
    frames_dir = tmp_path / "imgs"
    frames_dir.mkdir(parents=True)
    img_paths: list[Path] = []
    samples: list[FrameEvalSample] = []

    for i in range(4):
        p = frames_dir / f"f{i}.jpg"
        cv2.imwrite(str(p), np.full((240, 160, 3), 80, dtype=np.uint8))
        img_paths.append(p)
        gt = [(20.0, 20.0, 40.0, 40.0)] if i != 2 else [(20.0, 20.0, 21.0, 22.0)]
        preds = [Detection(20.0, 20.0, 40.0, 40.0, 0.75, "vehicle")] if i == 0 else []
        if i == 1:
            preds.append(Detection(90.0, 90.0, 110.0, 110.0, 0.50, "vehicle"))
        samples.append(FrameEvalSample(f"f{i}", float(i) * 0.5, 160, 240, gt, preds))

    bands = parse_distance_bands([{"name": "0-200m", "min_m": 0.0, "max_m": 200.0}, {"name": "200-400m", "min_m": 200.0, "max_m": 400.0}])
    bins = parse_distance_bands([[0.0, 50.0], [50.0, 150.0], [150.0, 400.0]])
    res = evaluate_eval_predictions(samples, bands, bins, conf_threshold=0.20, clip_duration_sec=2.0)

    plot_path = plot_distance_profile(res["profile_50m"], tmp_path / "profile.png")
    assert plot_path.is_file() and plot_path.stat().st_size > 0

    rendered = render_eval_frame(cv2.imread(str(img_paths[0])), samples[0], conf_threshold=0.20)
    assert rendered.shape == (240 + HEADER_HEIGHT_PX, 160, 3)

    picked = select_sample_frame_indices(samples, num_frames=2, fov_deg=78.0)
    assert 2 in picked

    video_path = render_eval_video(img_paths, samples, tmp_path / "out.mp4", conf_threshold=0.20, fps=2.0)
    assert video_path.is_file() and video_path.stat().st_size > 0
    cap = cv2.VideoCapture(str(video_path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    cap.release()


def test_run_evaluation_creates_report_and_deliverables(tmp_path: Path, monkeypatch) -> None:
    weights_path = tmp_path / "best.pt"
    YOLO("configs/model_tiny.yaml", task="detect", verbose=False).save(weights_path)

    cal_path = tmp_path / "val_calibration.json"
    cal_path.write_text(json.dumps({"best_threshold": 0.20}), encoding="utf-8")

    frames_dir = tmp_path / "eval_imgs"
    labels_dir = tmp_path / "eval_lbls"
    frames_dir.mkdir()
    labels_dir.mkdir()

    manifest: list[dict[str, object]] = []
    for i in range(3):
        img_p = frames_dir / f"eval_{i:06d}.jpg"
        cv2.imwrite(str(img_p), np.full((192, 108, 3), 50, dtype=np.uint8))
        (labels_dir / f"eval_{i:06d}.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        manifest.append({"clip_id": "eval", "role": "eval", "frame_idx": i * 15, "timestamp_sec": i * 0.5, "image_path": img_p.as_posix()})

    manifest_path = tmp_path / "eval.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(
        eval_mod,
        "predict_boxes",
        lambda *args, **kwargs: [Detection(48.6, 86.4, 59.4, 105.6, 0.80, "vehicle")],
    )

    cfg = {
        "eval_manifest": manifest_path.as_posix(),
        "labels_clean_dir": labels_dir.as_posix(),
        "weights_path": weights_path.as_posix(),
        "calibration_path": cal_path.as_posix(),
        "max_params": 500000,
        "imgsz": 640,
        "nms_iou": 0.45,
        "max_det": 300,
        "device": "cpu",
        "map_conf_floor": 0.01,
        "pinhole": {"ref_width_m": 1.8, "fov_deg": 78.0, "min_size_px": 1.0, "size_mode": "width"},
        "metrics": {
            "iou_match": 0.50,
            "clip_duration_sec": 1.5,
            "distance_bands": [{"name": "0-200m", "min_m": 0.0, "max_m": 200.0}, {"name": "200-400m", "min_m": 200.0, "max_m": 400.0}],
            "profile_bins_m": [[0.0, 50.0], [50.0, 200.0], [200.0, 400.0]],
        },
        "outputs": {
            "report_json": (tmp_path / "reports/eval_metrics.json").as_posix(),
            "profile_plot": (tmp_path / "reports/eval_distance_profile.png").as_posix(),
            "frames_dir": (tmp_path / "eval_frames").as_posix(),
            "video_path": (tmp_path / "eval_video/eval.mp4").as_posix(),
            "video_fps": 2.0,
            "num_sample_frames": 2,
        },
    }
    report = run_evaluation(cfg)
    assert report["param_count"] == 418155
    assert report["overall"]["tp"] == 3
    assert Path(report["artifacts"]["report_json"]).is_file()
    assert Path(report["artifacts"]["profile_plot"]).is_file()
    assert len(report["artifacts"]["sample_frames"]) == 2
    assert Path(report["artifacts"]["video_path"]).is_file()




def test_render_split_view_video_file_creates_dual_panel_video(tmp_path: Path) -> None:
    src_video = tmp_path / "src.mp4"
    writer = cv2.VideoWriter(str(src_video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 240))
    for _ in range(4):
        writer.write(np.full((240, 160, 3), 70, dtype=np.uint8))
    writer.release()

    out_video, n_frames, fps = render_split_view_video_file(
        video_path=src_video,
        out_path=tmp_path / "split.mp4",
        predict_fn=lambda _: [
            Detection(20.0, 20.0, 40.0, 40.0, 0.85, "vehicle"),
            Detection(75.0, 50.0, 76.0, 52.0, 0.45, "vehicle"),
        ],
        crop_xyxy=(50, 30, 110, 130),
        panel_size=(120, 180),
    )
    assert n_frames == 4
    assert fps == 30.0
    assert out_video.is_file() and out_video.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_video))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 242
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 180 + HEADER_HEIGHT_PX
    cap.release()


def test_compress_video_under_limit_shrinks_via_opencv_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(vis_mod, "_find_ffmpeg", lambda: None)
    src = tmp_path / "heavy.mp4"
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    for _ in range(60):
        writer.write(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    writer.release()

    orig_bytes = src.stat().st_size
    budget_mb = (orig_bytes * 0.65) / (1024.0 * 1024.0)
    out_path, out_frames, out_fps = compress_video_under_limit(src, max_size_mb=budget_mb, force_h264=False)
    assert out_path == src
    assert 0 < out_path.stat().st_size <= int(orig_bytes * 0.65)
    assert out_frames < 60
    assert out_fps < 30.0