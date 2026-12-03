import math
import pytest
from avd.eval.distance import (
    DistanceBand,
    assign_distance_band,
    box_reference_px,
    estimate_distance_m,
    focal_length_px,
    parse_distance_bands,
)


def test_focal_length_and_distance_estimation() -> None:
    f_px = focal_length_px(1080, 1920, fov_deg=78.0)
    expected_f = 1920.0 / (2.0 * math.tan(math.radians(39.0)))
    assert f_px == pytest.approx(expected_f)
    assert focal_length_px(1920, 1080, fov_deg=78.0) == pytest.approx(expected_f)

    d_width = estimate_distance_m((100.0, 200.0, 118.0, 240.0), 1080, 1920, ref_width_m=1.8, fov_deg=78.0)
    assert d_width == pytest.approx(expected_f * 1.8 / 18.0)

    d_min = estimate_distance_m(
        (100.0, 200.0, 140.0, 218.0),
        1080,
        1920,
        ref_width_m=1.8,
        fov_deg=78.0,
        size_mode="min_side",
    )
    assert d_min == pytest.approx(expected_f * 1.8 / 18.0)


def test_box_reference_clamps_and_validates() -> None:
    assert box_reference_px((10.0, 10.0, 10.2, 20.0), min_size_px=1.0) == 1.0
    with pytest.raises(ValueError):
        focal_length_px(0, 1920, 78.0)
    with pytest.raises(ValueError):
        focal_length_px(1080, 1920, 180.0)
    with pytest.raises(ValueError):
        box_reference_px((0.0, 0.0, 10.0, 10.0), size_mode="diagonal")


def test_parse_and_assign_distance_bands() -> None:
    bands = parse_distance_bands(
        [
            {"name": "0-200m", "min_m": 0.0, "max_m": 200.0},
            {"name": "200-400m", "min_m": 200.0, "max_m": 400.0},
        ]
    )
    assert bands == [DistanceBand("0-200m", 0.0, 200.0), DistanceBand("200-400m", 200.0, 400.0)]
    assert assign_distance_band(0.0, bands) == "0-200m"
    assert assign_distance_band(199.9, bands) == "0-200m"
    assert assign_distance_band(200.0, bands) == "200-400m"
    assert assign_distance_band(400.0, bands) == "200-400m"
    assert assign_distance_band(400.1, bands) is None

    bins = parse_distance_bands([[0.0, 50.0], [50.0, 100.0]])
    assert [b.name for b in bins] == ["0-50m", "50-100m"]
    assert assign_distance_band(50.0, bins) == "50-100m"