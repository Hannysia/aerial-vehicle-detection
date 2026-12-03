import argparse
import json
from pathlib import Path
from avd.config import load_yaml
from avd.eval.visualize import compress_video_under_limit, render_split_view_video_file
from avd.model.architecture import MAX_PARAMS
from avd.model.infer import load_trained_model, predict_boxes


def _default_eval_video_path(data_cfg_path: str) -> str:
    data_cfg = load_yaml(data_cfg_path)
    for item in data_cfg["videos"]:
        if item["id"] == "eval":
            return str(item["path"])
    raise ValueError(f"No eval video entry found in {data_cfg_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--video", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-size-mb", type=float, default=45.0)
    parser.add_argument("--compress-only", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.eval_config)
    out_path = args.out or cfg["outputs"]["video_path"]
    if args.compress_only:
        dst, n_frames, fps = compress_video_under_limit(out_path, max_size_mb=args.max_size_mb, force_h264=True)
        size_mb = dst.stat().st_size / (1024.0 * 1024.0)
        print(f"Compressed {dst.as_posix()} | {n_frames} frames @ {fps:.2f} fps | {size_mb:.2f} MB")
        return

    cal = json.loads(Path(cfg["calibration_path"]).read_text(encoding="utf-8"))
    conf = float(cal["best_threshold"])
    model = load_trained_model(cfg["weights_path"], max_params=int(cfg.get("max_params", MAX_PARAMS)))

    video_path = args.video or _default_eval_video_path(args.data_config)
    pin = cfg["pinhole"]

    dst, n_frames, fps = render_split_view_video_file(
        video_path=video_path,
        out_path=out_path,
        predict_fn=lambda bgr: predict_boxes(
            model,
            bgr,
            imgsz=int(cfg["imgsz"]),
            conf=conf,
            iou=float(cfg["nms_iou"]),
            max_det=int(cfg["max_det"]),
            device=str(cfg.get("device", "auto")),
        ),
        ref_width_m=float(pin["ref_width_m"]),
        fov_deg=float(pin["fov_deg"]),
        size_mode=str(pin.get("size_mode", "width")),
        min_size_px=float(pin.get("min_size_px", 1.0)),
        max_frames=args.max_frames,
        max_size_mb=args.max_size_mb,
    )
    size_mb = dst.stat().st_size / (1024.0 * 1024.0)
    print(f"Saved {dst.as_posix()} | {n_frames} frames @ {fps:.2f} fps | {size_mb:.2f} MB")

if __name__ == "__main__":
    main()