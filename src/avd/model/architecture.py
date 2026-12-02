from pathlib import Path
from typing import Any
import torch.nn as nn

MAX_PARAMS = 500_000


def unwrap_torch_model(model: Any) -> nn.Module:
    current = model
    while (
        hasattr(current, "model")
        and isinstance(current.model, nn.Module)
        and not isinstance(current.model, nn.Sequential)
    ):
        current = current.model
    if isinstance(current, nn.Module):
        return current
    raise TypeError(f"Expected YOLO or torch.nn.Module, got {type(model).__name__}")


def count_parameters(model: Any) -> int:
    torch_model = unwrap_torch_model(model)
    return sum(p.numel() for p in torch_model.parameters())


def assert_parameter_budget(model: Any, max_params: int = MAX_PARAMS) -> int:
    total = count_parameters(model)
    if total >= max_params:
        raise ValueError(f"Parameter count {total} must be strictly below {max_params}")
    return total


def get_detection_strides(model: Any) -> list[int]:
    torch_model = unwrap_torch_model(model)
    layers = torch_model if isinstance(torch_model, nn.Sequential) else getattr(torch_model, "model", None)
    if not isinstance(layers, nn.Sequential) or len(layers) == 0:
        raise ValueError("Model has no sequential layers")
    head = layers[-1]
    stride = getattr(head, "stride", None)
    if stride is None:
        raise ValueError("Detection head has no stride attribute")
    return [int(round(float(s))) for s in stride.tolist()]


def build_student_model(
    model_cfg_path: str | Path = "configs/model_tiny.yaml",
    pretrained_weights: str | Path | None = None,
    max_params: int = MAX_PARAMS,
    verbose: bool = False,
) -> tuple[Any, int]:
    from ultralytics import YOLO

    cfg_path = Path(model_cfg_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Model config not found: {cfg_path}")

    yolo = YOLO(str(cfg_path), task="detect", verbose=verbose)
    if pretrained_weights is not None:
        yolo = yolo.load(str(pretrained_weights))
    param_count = assert_parameter_budget(yolo, max_params=max_params)
    return yolo, param_count