import pytest
from avd.eval.distance import parse_distance_bands
from avd.eval.metrics import FrameEvalSample, evaluate_eval_predictions, evaluate_samples_by_bands
from avd.labeling.auto_label import Detection


def test_global_matching_assigns_tp_by_gt_band_and_fp_by_pred_band() -> None:
    bands = parse_distance_bands(
        [
            {"name": "0-200m", "min_m": 0.0, "max_m": 200.0},
            {"name": "200-400m", "min_m": 200.0, "max_m": 400.0},
        ]
    )
    samples = [
        FrameEvalSample(
            frame_id="f0",
            timestamp_sec=0.0,
            img_w=1080,
            img_h=1920,
            gt_boxes=[(100.0, 100.0, 111.0, 120.0)],
            predictions=[
                Detection(100.0, 100.0, 110.0, 120.0, 0.85, "vehicle"),
                Detection(500.0, 500.0, 509.0, 515.0, 0.40, "vehicle"),
                Detection(100.0, 100.0, 111.0, 120.0, 0.30, "vehicle"),
            ],
        )
    ]
    res = evaluate_samples_by_bands(
        samples,
        bands=bands,
        conf_threshold=0.20,
        iou_threshold=0.50,
        clip_duration_sec=30.0,
    )
    near, far = res["bands"]
    assert near["band"] == "0-200m"
    assert (near["tp"], near["fp"], near["fn"]) == (1, 1, 0)
    assert near["detection_rate"] == 1.0
    assert near["precision"] == 0.5
    assert near["false_alarms_per_min"] == 2.0
    assert near["time_to_first_detection_s"] == 0.0

    assert far["band"] == "200-400m"
    assert (far["tp"], far["fp"], far["fn"]) == (0, 1, 0)
    assert far["false_alarms_per_min"] == 2.0
    assert far["time_to_first_detection_s"] is None

    assert (res["overall"]["tp"], res["overall"]["fp"], res["overall"]["fn"]) == (1, 2, 0)


def test_ttfd_delay_and_map50_and_profile_bins() -> None:
    bands = parse_distance_bands(
        [
            {"name": "0-200m", "min_m": 0.0, "max_m": 200.0},
            {"name": "200-400m", "min_m": 200.0, "max_m": 400.0},
        ]
    )
    profile_bins = parse_distance_bands([[0.0, 150.0], [150.0, 200.0], [200.0, 300.0]])

    samples = [
        FrameEvalSample(
            frame_id="f0",
            timestamp_sec=0.0,
            img_w=1080,
            img_h=1920,
            gt_boxes=[(100.0, 100.0, 120.0, 120.0)],
            predictions=[
                Detection(100.0, 100.0, 120.0, 120.0, 0.90, "vehicle"),
                Detection(300.0, 300.0, 320.0, 320.0, 0.40, "vehicle"),
            ],
        ),
        FrameEvalSample(
            frame_id="f1",
            timestamp_sec=0.5,
            img_w=1080,
            img_h=1920,
            gt_boxes=[(100.0, 100.0, 120.0, 120.0), (400.0, 400.0, 409.0, 415.0)],
            predictions=[
                Detection(100.0, 100.0, 120.0, 120.0, 0.10, "vehicle"),
            ],
        ),
        FrameEvalSample(
            frame_id="f2",
            timestamp_sec=2.0,
            img_w=1080,
            img_h=1920,
            gt_boxes=[(400.0, 400.0, 409.0, 415.0)],
            predictions=[
                Detection(400.0, 400.0, 409.0, 415.0, 0.70, "vehicle"),
            ],
        ),
    ]
    res = evaluate_eval_predictions(
        samples,
        distance_bands=bands,
        profile_bins=profile_bins,
        conf_threshold=0.20,
        iou_threshold=0.50,
        clip_duration_sec=30.0,
        map_conf_floor=0.01,
    )
    near, far = res["bands"]
    assert (near["tp"], near["fp"], near["fn"]) == (1, 1, 1)
    assert near["detection_rate"] == 0.5
    assert near["precision"] == 0.5
    assert near["time_to_first_detection_s"] == 0.0
    assert near["map50"] == pytest.approx(0.8333, abs=1e-4)

    assert (far["tp"], far["fp"], far["fn"]) == (1, 0, 1)
    assert far["first_gt_time_s"] == 0.5
    assert far["first_tp_time_s"] == 2.0
    assert far["time_to_first_detection_s"] == 1.5
    assert far["map50"] == 0.5

    assert [b["band"] for b in res["profile_50m"]] == ["0-150m", "150-200m", "200-300m"]
    assert res["profile_50m"][0]["gt_count"] == 2
    assert res["profile_50m"][1]["gt_count"] == 0
    assert res["profile_50m"][2]["gt_count"] == 2




def test_per_track_ttfd_computes_mean_delay_per_vehicle() -> None:
    bands = parse_distance_bands(
        [
            {"name": "0-200m", "min_m": 0.0, "max_m": 200.0},
            {"name": "200-400m", "min_m": 200.0, "max_m": 400.0},
        ]
    )
    samples = [
        FrameEvalSample(
            frame_id="f0",
            timestamp_sec=0.0,
            img_w=1080,
            img_h=1920,
            gt_boxes=[(100.0, 100.0, 120.0, 120.0), (400.0, 400.0, 409.0, 415.0)],
            gt_track_ids=[1, 3],
            predictions=[Detection(100.0, 100.0, 120.0, 120.0, 0.90, "vehicle")],
        ),
        FrameEvalSample(
            frame_id="f1",
            timestamp_sec=0.5,
            img_w=1080,
            img_h=1920,
            gt_boxes=[(200.0, 200.0, 220.0, 220.0), (400.0, 400.0, 409.0, 415.0)],
            gt_track_ids=[2, 3],
            predictions=[],
        ),
        FrameEvalSample(
            frame_id="f2",
            timestamp_sec=1.0,
            img_w=1080,
            img_h=1920,
            gt_boxes=[(400.0, 400.0, 409.0, 415.0), (500.0, 500.0, 509.0, 515.0)],
            gt_track_ids=[3, 4],
            predictions=[Detection(400.0, 400.0, 409.0, 415.0, 0.80, "vehicle")],
        ),
        FrameEvalSample(
            frame_id="f3",
            timestamp_sec=1.5,
            img_w=1080,
            img_h=1920,
            gt_boxes=[(200.0, 200.0, 220.0, 220.0)],
            gt_track_ids=[2],
            predictions=[Detection(200.0, 200.0, 220.0, 220.0, 0.85, "vehicle")],
        ),
    ]
    res = evaluate_samples_by_bands(samples, bands=bands, conf_threshold=0.20, clip_duration_sec=30.0)
    near, far = res["bands"]
    assert near["ttfd_mode"] == "per_track_mean"
    assert near["tracks_total"] == 2
    assert near["tracks_detected"] == 2
    assert near["time_to_first_detection_s"] == 0.5
    assert near["ttfd_max_s"] == 1.0

    assert far["tracks_total"] == 2
    assert far["tracks_detected"] == 1
    assert far["time_to_first_detection_s"] == 1.0