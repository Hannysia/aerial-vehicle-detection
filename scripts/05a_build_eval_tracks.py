import argparse
from pathlib import Path
from avd.config import load_yaml
from avd.eval.tracks import build_eval_gt_tracks, render_gt_tracks_preview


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
    parser.add_argument("--out-json", default="data/labels_clean/eval_tracks.json")
    parser.add_argument("--out-video", default="outputs/reports/eval_gt_tracks_preview.mp4")
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()

    eval_cfg = load_yaml(args.eval_config)
    video_path = args.video or _default_eval_video_path(args.data_config)

    payload = build_eval_gt_tracks(
        eval_manifest_path=eval_cfg["eval_manifest"],
        labels_clean_dir=eval_cfg["labels_clean_dir"],
        video_path=video_path,
        out_json_path=args.out_json,
        flow_scale=0.5,
        max_missed_keyframes=1,
    )
    preview_path = render_gt_tracks_preview(payload, args.out_video, fps=args.fps)
    print(
        f"frames={payload['num_frames']} | boxes={payload['total_boxes']} | "
        f"unique_tracks={payload['num_tracks']} | avg_frames_per_track={payload['avg_track_frames']} | "
        f"single_frame_tracks={payload['single_frame_tracks']}"
    )
    print(f"json={Path(args.out_json).as_posix()} | preview={preview_path.as_posix()}")


if __name__ == "__main__":
    main()