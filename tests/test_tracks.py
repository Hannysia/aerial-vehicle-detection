import json
from pathlib import Path
import cv2
import numpy as np
from avd.eval.tracks import build_eval_gt_tracks, render_gt_tracks_preview


def test_build_eval_gt_tracks_links_moving_box_via_video_flow(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 240))
    rng = np.random.default_rng(7)
    patch = rng.integers(140, 250, size=(30, 30, 3), dtype=np.uint8)

    frames_dir = tmp_path / "frames"
    labels_dir = tmp_path / "labels"
    frames_dir.mkdir()
    labels_dir.mkdir()

    for idx in range(4):
        frame = np.full((240, 160, 3), 40, dtype=np.uint8)
        y1 = 60 + idx * 10
        frame[y1 : y1 + 30, 60:90] = patch
        writer.write(frame)
        if idx in (0, 3):
            cv2.imwrite(str(frames_dir / f"eval_{idx:06d}.jpg"), frame)
            cx = 75.0 / 160.0
            cy = (y1 + 15.0) / 240.0
            nw = 30.0 / 160.0
            nh = 30.0 / 240.0
            (labels_dir / f"eval_{idx:06d}.txt").write_text(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8")
    writer.release()

    manifest = [
        {"clip_id": "eval", "role": "eval", "frame_idx": 0, "timestamp_sec": 0.0, "image_path": (frames_dir / "eval_000000.jpg").as_posix()},
        {"clip_id": "eval", "role": "eval", "frame_idx": 3, "timestamp_sec": 0.1, "image_path": (frames_dir / "eval_000003.jpg").as_posix()},
    ]
    manifest_path = tmp_path / "eval.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    payload = build_eval_gt_tracks(
        eval_manifest_path=manifest_path,
        labels_clean_dir=labels_dir,
        video_path=video_path,
        out_json_path=tmp_path / "eval_tracks.json",
        flow_scale=1.0,
    )
    assert payload["num_tracks"] == 1
    assert payload["frames"][0]["boxes"][0]["track_id"] == 1
    assert payload["frames"][1]["boxes"][0]["track_id"] == 1

    preview = render_gt_tracks_preview(payload, tmp_path / "preview.mp4", fps=2.0)
    assert preview.is_file() and preview.stat().st_size > 0