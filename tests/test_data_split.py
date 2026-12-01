from pathlib import Path
import cv2
import numpy as np
import pytest
from avd.data.extract_frames import (
    assert_no_eval_leakage,
    select_frame_indices,
    trim_and_downsample_video,
)

def _make_records(clip_id: str, role: str, timestamps: list[float]) -> list[dict]:
    return [
        {
            "clip_id": clip_id,
            "role": role,
            "frame_idx": i,
            "timestamp_sec": t,
            "width": 1920,
            "height": 1080,
            "native_fps": 30.0,
            "target_fps": 3.0,
            "image_path": f"data/frames/{role}/{clip_id}_{i:06d}.jpg",
        }
        for i, t in enumerate(timestamps)
    ]


def test_select_frame_indices_matches_target_fps() -> None:
    indices_30 = select_frame_indices(1800, 30.0, 5.0, start_sec=0.0, end_sec=30.0)
    assert len(indices_30) == 150
    assert indices_30[0] == 0
    assert indices_30[1] == 6
    assert indices_30[-1] == 894

    indices_24 = select_frame_indices(600, 24.0, 3.0, start_sec=0.0, end_sec=None)
    assert len(indices_24) == 75


def test_assert_no_eval_leakage_passes_for_disjoint_clips() -> None:
    train_recs = _make_records("train_a", "train", [0.0, 1.0])
    val_recs = _make_records("train_c", "val", [0.0, 1.0])
    eval_recs = _make_records("eval_near", "eval", [0.0, 1.0])
    assert_no_eval_leakage(train_recs, val_recs, eval_recs)


def test_assert_no_eval_leakage_catches_clip_overlap() -> None:
    train_recs = _make_records("train_a", "train", [0.0, 1.0])
    val_recs = _make_records("train_c", "val", [0.0, 1.0])
    eval_recs = _make_records("train_a", "eval", [0.0])
    with pytest.raises(AssertionError):
        assert_no_eval_leakage(train_recs, val_recs, eval_recs)

    val_overlap = _make_records("train_a", "val", [2.0])
    with pytest.raises(AssertionError):
        assert_no_eval_leakage(train_recs, val_overlap, _make_records("eval_near", "eval", [0.0]))


def test_assert_no_eval_leakage_catches_wrong_role() -> None:
    train_recs = _make_records("train_a", "train", [0.0])
    bad_val = _make_records("train_c", "train", [0.0])
    eval_recs = _make_records("eval_near", "eval", [0.0])
    with pytest.raises(AssertionError):
        assert_no_eval_leakage(train_recs, bad_val, eval_recs)




def test_trim_and_downsample_video_produces_expected_fps_and_frames(tmp_path: Path) -> None:
    src = tmp_path / "src.mp4"
    dst = tmp_path / "dst.mp4"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (64, 64))
    assert writer.isOpened()
    try:
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        for _ in range(60):
            writer.write(frame)
    finally:
        writer.release()

    meta = trim_and_downsample_video(src, dst, target_fps=30.0, start_sec=0.0, end_sec=0.5)
    assert dst.is_file()
    assert meta.extracted_frames == 15
    assert meta.total_frames == 15
    assert meta.width == 64
    assert meta.height == 64
    assert meta.native_fps == pytest.approx(30.0, abs=0.1)