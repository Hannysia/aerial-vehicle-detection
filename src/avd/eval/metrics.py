from dataclasses import dataclass
from statistics import median
from typing import Any, Sequence
from avd.eval.distance import DistanceBand, assign_distance_band, estimate_distance_m
from avd.labeling.auto_label import Detection, compute_iou


@dataclass(frozen=True)
class FrameEvalSample:
    frame_id: str
    timestamp_sec: float
    img_w: int
    img_h: int
    gt_boxes: list[tuple[float, float, float, float]]
    predictions: list[Detection]
    gt_track_ids: list[int] | None = None


def match_frame_detections(
    gt_boxes: Sequence[tuple[float, float, float, float]],
    sorted_preds: Sequence[Detection],
    iou_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    matched_gt: set[int] = set()
    matched_pairs: list[tuple[int, int]] = []
    unmatched_preds: list[int] = []
    for pred_idx, det in enumerate(sorted_preds):
        det_box = (det.x1, det.y1, det.x2, det.y2)
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            iou = compute_iou(det_box, gt_box)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            matched_pairs.append((pred_idx, best_gt_idx))
        else:
            unmatched_preds.append(pred_idx)
    unmatched_gt = [idx for idx in range(len(gt_boxes)) if idx not in matched_gt]
    return matched_pairs, unmatched_preds, unmatched_gt


def _compute_ap50(scored_records: Sequence[tuple[float, int]], total_gt: int) -> float:
    if total_gt <= 0 or not scored_records:
        return 0.0
    ordered = sorted(scored_records, key=lambda item: item[0], reverse=True)
    recalls: list[float] = []
    precisions: list[float] = []
    tp_cum = 0
    fp_cum = 0
    for _, is_tp in ordered:
        if is_tp:
            tp_cum += 1
        else:
            fp_cum += 1
        recalls.append(tp_cum / total_gt)
        precisions.append(tp_cum / (tp_cum + fp_cum))

    mrec = [0.0, *recalls, 1.0]
    mpre = [0.0, *precisions, 0.0]
    for idx in range(len(mpre) - 2, -1, -1):
        if mpre[idx] < mpre[idx + 1]:
            mpre[idx] = mpre[idx + 1]

    ap = 0.0
    for idx in range(len(mrec) - 1):
        if mrec[idx + 1] != mrec[idx]:
            ap += (mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]
    return float(ap)


def _infer_clip_duration_sec(ordered_samples: Sequence[FrameEvalSample]) -> float:
    if len(ordered_samples) < 2:
        raise ValueError("clip_duration_sec must be provided when evaluating fewer than 2 frames")
    deltas = [
        b.timestamp_sec - a.timestamp_sec
        for a, b in zip(ordered_samples, ordered_samples[1:])
        if b.timestamp_sec > a.timestamp_sec
    ]
    if not deltas:
        raise ValueError("Cannot infer clip duration from non-increasing timestamps")
    step_sec = float(median(deltas))
    return float((ordered_samples[-1].timestamp_sec - ordered_samples[0].timestamp_sec) + step_sec)


def _compute_track_ttfd_stats(
    track_first_gt: dict[int, float],
    track_first_tp: dict[int, float],
) -> dict[str, Any]:
    delays = [
        max(0.0, track_first_tp[tid] - track_first_gt[tid])
        for tid in track_first_tp
        if tid in track_first_gt
    ]
    return {
        "tracks_total": len(track_first_gt),
        "tracks_detected": len(delays),
        "mean_s": (sum(delays) / len(delays)) if delays else None,
        "median_s": float(median(delays)) if delays else None,
        "max_s": max(delays) if delays else None,
    }


def _finalize_bucket(
    name: str,
    min_m: float | None,
    max_m: float | None,
    tp: int,
    fp: int,
    fn: int,
    duration_min: float,
    num_frames: int,
    first_gt_time: float | None,
    first_tp_time: float | None,
    ap50: float,
    track_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gt_count = tp + fn
    pred_count = tp + fp
    precision = tp / pred_count if pred_count > 0 else 0.0
    detection_rate = tp / gt_count if gt_count > 0 else 0.0
    f1 = (2.0 * precision * detection_rate / (precision + detection_rate)) if (precision + detection_rate) > 0 else 0.0
    if track_stats is not None:
        ttfd_val = track_stats["mean_s"]
        ttfd_median = track_stats["median_s"]
        ttfd_max = track_stats["max_s"]
        tracks_total = int(track_stats["tracks_total"])
        tracks_detected = int(track_stats["tracks_detected"])
        ttfd_mode = "per_track_mean"
    else:
        ttfd_val = (first_tp_time - first_gt_time) if (first_gt_time is not None and first_tp_time is not None) else None
        ttfd_median = None
        ttfd_max = None
        tracks_total = None
        tracks_detected = None
        ttfd_mode = "band_first_detection"
    return {
        "band": name,
        "min_m": min_m,
        "max_m": max_m,
        "gt_count": int(gt_count),
        "pred_count": int(pred_count),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "detection_rate": round(detection_rate, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "false_alarms_per_min": round(fp / duration_min, 4),
        "false_alarms_per_60_frames": round(fp * 60.0 / num_frames, 4),
        "first_gt_time_s": round(first_gt_time, 4) if first_gt_time is not None else None,
        "first_tp_time_s": round(first_tp_time, 4) if first_tp_time is not None else None,
        "time_to_first_detection_s": round(ttfd_val, 4) if ttfd_val is not None else None,
        "ttfd_median_s": round(ttfd_median, 4) if ttfd_median is not None else None,
        "ttfd_max_s": round(ttfd_max, 4) if ttfd_max is not None else None,
        "tracks_total": tracks_total,
        "tracks_detected": tracks_detected,
        "ttfd_mode": ttfd_mode,
        "map50": round(ap50, 4),
    }


def evaluate_samples_by_bands(
    samples: Sequence[FrameEvalSample],
    bands: Sequence[DistanceBand],
    conf_threshold: float,
    iou_threshold: float = 0.50,
    ref_width_m: float = 1.8,
    fov_deg: float = 78.0,
    size_mode: str = "width",
    min_size_px: float = 1.0,
    clip_duration_sec: float | None = None,
    map_conf_floor: float = 0.01,
) -> dict[str, Any]:
    if not samples:
        raise ValueError("Evaluation samples must not be empty")
    ordered = sorted(samples, key=lambda s: (s.timestamp_sec, s.frame_id))
    duration_sec = float(clip_duration_sec) if clip_duration_sec is not None else _infer_clip_duration_sec(ordered)
    if duration_sec <= 0.0:
        raise ValueError(f"clip_duration_sec must be positive, got {duration_sec}")
    duration_min = duration_sec / 60.0

    has_tracks = any(s.gt_track_ids is not None for s in ordered)
    band_names = [b.name for b in bands]
    counts: dict[str, dict[str, int]] = {name: {"tp": 0, "fp": 0, "fn": 0} for name in band_names}
    overall_counts = {"tp": 0, "fp": 0, "fn": 0}
    first_gt: dict[str, float | None] = {name: None for name in band_names}
    first_tp: dict[str, float | None] = {name: None for name in band_names}
    track_first_gt: dict[str, dict[int, float]] = {name: {} for name in band_names}
    track_first_tp: dict[str, dict[int, float]] = {name: {} for name in band_names}
    overall_track_first_gt: dict[int, float] = {}
    overall_track_first_tp: dict[int, float] = {}
    overall_first_gt: float | None = None
    overall_first_tp: float | None = None
    ap_records: dict[str, list[tuple[float, int]]] = {name: [] for name in band_names}
    overall_ap_records: list[tuple[float, int]] = []
    overall_gt_total = 0

    for sample in ordered:
        if sample.gt_track_ids is not None and len(sample.gt_track_ids) != len(sample.gt_boxes):
            raise ValueError(
                f"Track IDs count ({len(sample.gt_track_ids)}) does not match GT boxes ({len(sample.gt_boxes)}) in {sample.frame_id}"
            )
        gt_bands = [
            assign_distance_band(
                estimate_distance_m(
                    box,
                    sample.img_w,
                    sample.img_h,
                    ref_width_m=ref_width_m,
                    fov_deg=fov_deg,
                    size_mode=size_mode,
                    min_size_px=min_size_px,
                ),
                bands,
            )
            for box in sample.gt_boxes
        ]
        overall_gt_total += len(sample.gt_boxes)
        if sample.gt_boxes and overall_first_gt is None:
            overall_first_gt = sample.timestamp_sec
        for gt_idx, bname in enumerate(gt_bands):
            if bname is not None and first_gt[bname] is None:
                first_gt[bname] = sample.timestamp_sec
            if sample.gt_track_ids is not None:
                tid = int(sample.gt_track_ids[gt_idx])
                overall_track_first_gt.setdefault(tid, sample.timestamp_sec)
                if bname is not None:
                    track_first_gt[bname].setdefault(tid, sample.timestamp_sec)

        preds_conf = sorted(
            (d for d in sample.predictions if d.score >= conf_threshold),
            key=lambda d: d.score,
            reverse=True,
        )
        matched_pairs, unmatched_preds, unmatched_gt = match_frame_detections(
            sample.gt_boxes,
            preds_conf,
            iou_threshold=iou_threshold,
        )
        overall_counts["tp"] += len(matched_pairs)
        overall_counts["fp"] += len(unmatched_preds)
        overall_counts["fn"] += len(unmatched_gt)
        if matched_pairs and overall_first_tp is None:
            overall_first_tp = sample.timestamp_sec

        for _, gt_idx in matched_pairs:
            bname = gt_bands[gt_idx]
            if bname is not None:
                counts[bname]["tp"] += 1
                if first_tp[bname] is None:
                    first_tp[bname] = sample.timestamp_sec
            if sample.gt_track_ids is not None:
                tid = int(sample.gt_track_ids[gt_idx])
                overall_track_first_tp.setdefault(tid, sample.timestamp_sec)
                if bname is not None:
                    track_first_tp[bname].setdefault(tid, sample.timestamp_sec)
        for gt_idx in unmatched_gt:
            bname = gt_bands[gt_idx]
            if bname is not None:
                counts[bname]["fn"] += 1
        for pred_idx in unmatched_preds:
            det = preds_conf[pred_idx]
            det_dist = estimate_distance_m(
                (det.x1, det.y1, det.x2, det.y2),
                sample.img_w,
                sample.img_h,
                ref_width_m=ref_width_m,
                fov_deg=fov_deg,
                size_mode=size_mode,
                min_size_px=min_size_px,
            )
            bname = assign_distance_band(det_dist, bands)
            if bname is not None:
                counts[bname]["fp"] += 1

        preds_map = sorted(
            (d for d in sample.predictions if d.score >= map_conf_floor),
            key=lambda d: d.score,
            reverse=True,
        )
        map_matched, map_unmatched, _ = match_frame_detections(
            sample.gt_boxes,
            preds_map,
            iou_threshold=iou_threshold,
        )
        for pred_idx, gt_idx in map_matched:
            sc = float(preds_map[pred_idx].score)
            overall_ap_records.append((sc, 1))
            bname = gt_bands[gt_idx]
            if bname is not None:
                ap_records[bname].append((sc, 1))
        for pred_idx in map_unmatched:
            det = preds_map[pred_idx]
            sc = float(det.score)
            overall_ap_records.append((sc, 0))
            det_dist = estimate_distance_m(
                (det.x1, det.y1, det.x2, det.y2),
                sample.img_w,
                sample.img_h,
                ref_width_m=ref_width_m,
                fov_deg=fov_deg,
                size_mode=size_mode,
                min_size_px=min_size_px,
            )
            bname = assign_distance_band(det_dist, bands)
            if bname is not None:
                ap_records[bname].append((sc, 0))

    num_frames = len(ordered)
    band_results: list[dict[str, Any]] = []
    for band in bands:
        c = counts[band.name]
        gt_total = c["tp"] + c["fn"]
        ap50 = _compute_ap50(ap_records[band.name], total_gt=gt_total)
        b_track_stats = (
            _compute_track_ttfd_stats(track_first_gt[band.name], track_first_tp[band.name])
            if has_tracks
            else None
        )
        band_results.append(
            _finalize_bucket(
                name=band.name,
                min_m=band.min_m,
                max_m=band.max_m,
                tp=c["tp"],
                fp=c["fp"],
                fn=c["fn"],
                duration_min=duration_min,
                num_frames=num_frames,
                first_gt_time=first_gt[band.name],
                first_tp_time=first_tp[band.name],
                ap50=ap50,
                track_stats=b_track_stats,
            )
        )

    overall_ap50 = _compute_ap50(overall_ap_records, total_gt=overall_gt_total)
    overall_track_stats = (
        _compute_track_ttfd_stats(overall_track_first_gt, overall_track_first_tp)
        if has_tracks
        else None
    )
    overall = _finalize_bucket(
        name="overall",
        min_m=None,
        max_m=None,
        tp=overall_counts["tp"],
        fp=overall_counts["fp"],
        fn=overall_counts["fn"],
        duration_min=duration_min,
        num_frames=num_frames,
        first_gt_time=overall_first_gt,
        first_tp_time=overall_first_tp,
        ap50=overall_ap50,
        track_stats=overall_track_stats,
    )
    return {
        "conf_threshold": float(conf_threshold),
        "iou_threshold": float(iou_threshold),
        "clip_duration_sec": round(duration_sec, 4),
        "bands": band_results,
        "overall": overall,
    }


def evaluate_eval_predictions(
    samples: Sequence[FrameEvalSample],
    distance_bands: Sequence[DistanceBand],
    profile_bins: Sequence[DistanceBand],
    conf_threshold: float,
    iou_threshold: float = 0.50,
    ref_width_m: float = 1.8,
    fov_deg: float = 78.0,
    size_mode: str = "width",
    min_size_px: float = 1.0,
    clip_duration_sec: float | None = None,
    map_conf_floor: float = 0.01,
) -> dict[str, Any]:
    main_eval = evaluate_samples_by_bands(
        samples=samples,
        bands=distance_bands,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        ref_width_m=ref_width_m,
        fov_deg=fov_deg,
        size_mode=size_mode,
        min_size_px=min_size_px,
        clip_duration_sec=clip_duration_sec,
        map_conf_floor=map_conf_floor,
    )
    profile_eval = evaluate_samples_by_bands(
        samples=samples,
        bands=profile_bins,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        ref_width_m=ref_width_m,
        fov_deg=fov_deg,
        size_mode=size_mode,
        min_size_px=min_size_px,
        clip_duration_sec=clip_duration_sec,
        map_conf_floor=map_conf_floor,
    )
    return {
        **main_eval,
        "profile_50m": profile_eval["bands"],
    }