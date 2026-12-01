"""Camera frames as small colour-mapped JPEGs for a phone.

JPEG, not PNG: shot noise defeats PNG's compression, making a frame ~40x larger.
"""

import io
import math

import numpy as np
from matplotlib import colormaps
from PIL import Image

COLOUR_MAPS = ("viridis", "inferno", "magma", "cividis", "gray")
MAX_SIDE_PX = 1024
AUTO_LEVEL_PERCENTILES = (0.5, 99.5)
JPEG_QUALITY = 85
MAX_PROJECTION_POINTS = 400


def render_jpeg(
    image: np.ndarray,
    colour_map: str = "viridis",
    levels: tuple[float, float] | None = None,
    max_side: int = MAX_SIDE_PX,
) -> tuple[bytes, tuple[float, float]]:
    """Return the frame as a JPEG no larger than ``max_side``, and the levels used.

    Larger frames are binned by block means. ``levels=None`` picks them from
    the frame's percentiles.
    """
    frame = _binned(_plane(image).astype(np.float32), max_side)
    low, high = _auto_levels(frame) if levels is None else map(float, levels)
    if high <= low:
        high = low + 1.0
    scaled = np.nan_to_num((frame - low) / (high - low), nan=0.0)
    indices = (np.clip(scaled, 0.0, 1.0) * 255).astype(np.uint8)
    lut = (colormaps[colour_map](np.linspace(0.0, 1.0, 256))[:, :3] * 255).astype(
        np.uint8
    )
    buffer = io.BytesIO()
    Image.fromarray(lut[indices]).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue(), (low, high)


def frame_summary(image: np.ndarray) -> dict:
    """Full-resolution statistics and the projections along x and y.

    The x projection sums each column (one value per x), the y projection each
    row; both are binned to at most MAX_PROJECTION_POINTS for a phone.
    """
    frame = _plane(image).astype(np.float64)
    finite = np.isfinite(frame)
    values = frame[finite]
    stats = (
        {
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "std": float(values.std()),
        }
        if values.size
        else {}
    )
    filled = np.where(finite, frame, 0.0)
    return {
        "stats": stats,
        "x_projection": _binned_profile(filled.sum(axis=0)),
        "y_projection": _binned_profile(filled.sum(axis=1)),
    }


def _binned_profile(profile: np.ndarray) -> list[float]:
    factor = math.ceil(len(profile) / MAX_PROJECTION_POINTS)
    if factor > 1:
        usable = len(profile) // factor * factor
        profile = profile[:usable].reshape(-1, factor).mean(axis=1)
    return [float(v) for v in profile]


def _plane(image: np.ndarray) -> np.ndarray:
    """A 2-D frame from a mono, RGB(A) or stacked image."""
    if image.ndim == 3 and image.shape[-1] in (3, 4):
        return image[..., :3].mean(axis=-1)
    if image.ndim > 2:
        return image[(0,) * (image.ndim - 2)]
    return image


def _binned(frame: np.ndarray, max_side: int) -> np.ndarray:
    factor = math.ceil(max(frame.shape) / max_side)
    if factor <= 1:
        return frame
    rows, cols = (n // factor * factor for n in frame.shape)
    return (
        frame[:rows, :cols]
        .reshape(rows // factor, factor, cols // factor, factor)
        .mean(axis=(1, 3))
    )


def _auto_levels(frame: np.ndarray) -> tuple[float, float]:
    finite = frame[np.isfinite(frame)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(finite, AUTO_LEVEL_PERCENTILES)
    return float(low), float(high)
