from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any
import cv2


@dataclass(frozen=True)
class VideoMeta:
    clip_id: str
    role: str
    path: str
    width: int
    height: int
    native_fps: float
    total_frames: int
    duration_sec: float
    start_sec: float
    end_sec: float | None
    extracted_frames: int = 0


def probe_video(
    video_path: str | Path,
    clip_id: str,
    role: str,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> VideoMeta:
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if native_fps <= 0 or total_frames <= 0:
        raise ValueError(f"Invalid video metadata in {path}: fps={native_fps}, frames={total_frames}")
    return VideoMeta(
        clip_id=clip_id,
        role=role,
        path=path.as_posix(),
        width=width,
        height=height,
        native_fps=native_fps,
        total_frames=total_frames,
        duration_sec=total_frames / native_fps,
        start_sec=start_sec,
        end_sec=end_sec,
    )


def select_frame_indices(
    total_frames: int,
    native_fps: float,
    target_fps: float,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> list[int]:
    if total_frames <= 0 or native_fps <= 0 or target_fps <= 0:
        raise ValueError("total_frames, native_fps, and target_fps must be positive")
    start_frame = max(0, int(round(start_sec * native_fps)))
    end_frame = total_frames if end_sec is None else min(total_frames, int(round(end_sec * native_fps)))
    if end_frame <= start_frame:
        return []
    effective_fps = min(target_fps, native_fps)
    step_sec = 1.0 / effective_fps
    start_t = start_frame / native_fps
    selected: list[int] = []
    for frame_idx in range(start_frame, end_frame):
        t = frame_idx / native_fps
        next_t = start_t + len(selected) * step_sec
        if t + 1e-9 >= next_t:
            selected.append(frame_idx)
    return selected


def assert_no_eval_leakage(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
) -> None:
    if any(r["role"] != "train" for r in train_records):
        raise AssertionError("Found non-train role in train records")
    if any(r["role"] != "val" for r in val_records):
        raise AssertionError("Found non-val role in val records")
    if any(r["role"] != "eval" for r in eval_records):
        raise AssertionError("Found non-eval role in eval records")
    train_clips = {r["clip_id"] for r in train_records}
    val_clips = {r["clip_id"] for r in val_records}
    eval_clips = {r["clip_id"] for r in eval_records}
    if (train_clips & val_clips) or (train_clips & eval_clips) or (val_clips & eval_clips):
        raise AssertionError("Clip ID overlap across train, val, and eval")
    train_paths = {r["image_path"] for r in train_records}
    val_paths = {r["image_path"] for r in val_records}
    eval_paths = {r["image_path"] for r in eval_records}
    if (train_paths & val_paths) or (train_paths & eval_paths) or (val_paths & eval_paths):
        raise AssertionError("Image path overlap across splits")


def _extract_selected_frames(
    video_path: Path,
    frame_to_output: dict[int, Path],
    jpeg_quality: int,
) -> None:
    if not frame_to_output:
        return
    max_idx = max(frame_to_output)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")
    try:
        current_idx = 0
        while current_idx <= max_idx:
            if not cap.grab():
                break
            out_path = frame_to_output.get(current_idx)
            if out_path is not None:
                ok, frame = cap.retrieve()
                if not ok:
                    raise OSError(f"Failed to retrieve frame {current_idx} from {video_path}")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            current_idx += 1
    finally:
        cap.release()


def _build_clip_candidates(
    meta: VideoMeta,
    target_fps: float,
) -> list[dict[str, Any]]:
    indices = select_frame_indices(
        total_frames=meta.total_frames,
        native_fps=meta.native_fps,
        target_fps=target_fps,
        start_sec=meta.start_sec,
        end_sec=meta.end_sec,
    )
    return [
        {
            "clip_id": meta.clip_id,
            "role": meta.role,
            "frame_idx": idx,
            "timestamp_sec": round(idx / meta.native_fps, 4),
            "width": meta.width,
            "height": meta.height,
            "native_fps": meta.native_fps,
            "target_fps": target_fps,
            "image_path": "",
        }
        for idx in indices
    ]


def _assign_paths(records: list[dict[str, Any]], frames_dir: Path, split: str) -> list[dict[str, Any]]:
    return [
        {
            **rec,
            "split": split,
            "image_path": (frames_dir / split / f"{rec['clip_id']}_{rec['frame_idx']:06d}.jpg").as_posix(),
        }
        for rec in records
    ]


def _clear_split_jpegs(frames_dir: Path, splits: tuple[str, ...]) -> None:
    for split in splits:
        split_dir = frames_dir / split
        if split_dir.is_dir():
            for jpg in split_dir.glob("*.jpg"):
                jpg.unlink()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def prepare_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    frames_dir = Path(cfg["frames_dir"])
    manifests_dir = Path(cfg["manifests_dir"])
    jpeg_quality = int(cfg.get("jpeg_quality", 95))

    metas: list[VideoMeta] = []
    by_role: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "eval": []}
    video_paths_by_id: dict[str, Path] = {}

    for v in cfg["videos"]:
        meta = probe_video(
            video_path=v["path"],
            clip_id=v["id"],
            role=v["role"],
            start_sec=float(v.get("start_sec", 0.0)),
            end_sec=v.get("end_sec"),
        )
        if meta.role not in by_role:
            raise ValueError(f"Unsupported role: {meta.role}")
        metas.append(meta)
        video_paths_by_id[meta.clip_id] = Path(v["path"])
        by_role[meta.role].extend(_build_clip_candidates(meta, float(v["target_fps"])))

    train_records = _assign_paths(by_role["train"], frames_dir, "train")
    val_records = _assign_paths(by_role["val"], frames_dir, "val")
    eval_records = _assign_paths(by_role["eval"], frames_dir, "eval")

    assert_no_eval_leakage(train_records, val_records, eval_records)

    _clear_split_jpegs(frames_dir, ("train", "val", "eval"))

    all_kept = train_records + val_records + eval_records
    kept_counts: dict[str, int] = {}
    frames_by_clip: dict[str, dict[int, Path]] = {}
    for rec in all_kept:
        cid = rec["clip_id"]
        kept_counts[cid] = kept_counts.get(cid, 0) + 1
        frames_by_clip.setdefault(cid, {})[rec["frame_idx"]] = Path(rec["image_path"])

    for cid, frame_map in frames_by_clip.items():
        _extract_selected_frames(video_paths_by_id[cid], frame_map, jpeg_quality)

    enriched_metas = [
        asdict(VideoMeta(**{**asdict(m), "extracted_frames": kept_counts.get(m.clip_id, 0)}))
        for m in metas
    ]
    _write_json(manifests_dir / "videos_meta.json", enriched_metas)
    _write_json(manifests_dir / "train.json", train_records)
    _write_json(manifests_dir / "val.json", val_records)
    _write_json(manifests_dir / "eval.json", eval_records)

    return {
        "videos": enriched_metas,
        "counts": {
            "train": len(train_records),
            "val": len(val_records),
            "eval": len(eval_records),
        },
    }