from dataclasses import dataclass
import math
from typing import Any, Sequence


@dataclass(frozen=True)
class DistanceBand:
    name: str
    min_m: float
    max_m: float


def parse_distance_bands(
    raw_bands: Sequence[dict[str, Any] | Sequence[float] | DistanceBand],
) -> list[DistanceBand]:
    bands: list[DistanceBand] = []
    for item in raw_bands:
        if isinstance(item, DistanceBand):
            bands.append(item)
        elif isinstance(item, dict):
            min_m = float(item["min_m"])
            max_m = float(item["max_m"])
            if max_m <= min_m:
                raise ValueError(f"Invalid band range: {min_m}..{max_m}")
            name = str(item.get("name") or f"{min_m:g}-{max_m:g}m")
            bands.append(DistanceBand(name=name, min_m=min_m, max_m=max_m))
        elif len(item) == 2:
            min_m = float(item[0])
            max_m = float(item[1])
            if max_m <= min_m:
                raise ValueError(f"Invalid band range: {min_m}..{max_m}")
            bands.append(DistanceBand(name=f"{min_m:g}-{max_m:g}m", min_m=min_m, max_m=max_m))
        else:
            raise ValueError(f"Unsupported band specification: {item}")
    return sorted(bands, key=lambda b: (b.min_m, b.max_m))


def focal_length_px(img_w: int, img_h: int, fov_deg: float = 78.0) -> float:
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got {img_w}x{img_h}")
    if not (0.0 < fov_deg < 180.0):
        raise ValueError(f"fov_deg must be in (0, 180), got {fov_deg}")
    return max(img_w, img_h) / (2.0 * math.tan(math.radians(fov_deg) / 2.0))


def box_reference_px(
    box_xyxy: tuple[float, float, float, float],
    size_mode: str = "width",
    min_size_px: float = 1.0,
) -> float:
    x1, y1, x2, y2 = box_xyxy
    w = max(0.0, float(x2) - float(x1))
    h = max(0.0, float(y2) - float(y1))
    if size_mode == "width":
        size = w
    elif size_mode == "min_side":
        size = min(w, h)
    elif size_mode == "height":
        size = h
    else:
        raise ValueError(f"Unsupported size_mode: {size_mode}")
    return max(float(min_size_px), size)


def estimate_distance_m(
    box_xyxy: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    ref_width_m: float = 1.8,
    fov_deg: float = 78.0,
    size_mode: str = "width",
    min_size_px: float = 1.0,
) -> float:
    if ref_width_m <= 0.0:
        raise ValueError(f"ref_width_m must be positive, got {ref_width_m}")
    f_px = focal_length_px(img_w, img_h, fov_deg=fov_deg)
    size_px = box_reference_px(box_xyxy, size_mode=size_mode, min_size_px=min_size_px)
    return f_px * float(ref_width_m) / size_px


def assign_distance_band(
    distance_m: float,
    bands: Sequence[DistanceBand],
) -> str | None:
    last_idx = len(bands) - 1
    for idx, band in enumerate(bands):
        has_contiguous_next = idx < last_idx and math.isclose(band.max_m, bands[idx + 1].min_m)
        if has_contiguous_next:
            if band.min_m <= distance_m < band.max_m:
                return band.name
        elif band.min_m <= distance_m <= band.max_m:
            return band.name
    return None