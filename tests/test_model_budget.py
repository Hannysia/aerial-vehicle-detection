import pytest
import torch
import torch.nn as nn
from avd.model.architecture import (
    MAX_PARAMS,
    assert_parameter_budget,
    build_student_model,
    get_detection_strides,
)


def test_student_model_fits_budget_and_p2_p4_strides() -> None:
    yolo, param_count = build_student_model("configs/model_tiny.yaml", pretrained_weights=None)
    strides = get_detection_strides(yolo)
    assert 0 < param_count < MAX_PARAMS
    assert strides == [4, 8, 16]
    assert 32 not in strides
    assert yolo.model.model[-1].nc == 1


def test_student_model_forward_pass_output_shapes() -> None:
    yolo, _ = build_student_model("configs/model_tiny.yaml", pretrained_weights=None)
    yolo.model.eval()
    with torch.no_grad():
        preds, raw = yolo.model(torch.zeros(1, 3, 256, 256))
    assert preds.shape == (1, 5, 5376)
    assert [tuple(feat.shape[-2:]) for feat in raw["feats"]] == [(64, 64), (32, 32), (16, 16)]


def test_assert_parameter_budget_rejects_limit_or_above() -> None:
    layer = nn.Linear(10, 10)
    assert assert_parameter_budget(layer, max_params=111) == 110
    with pytest.raises(ValueError):
        assert_parameter_budget(layer, max_params=110)