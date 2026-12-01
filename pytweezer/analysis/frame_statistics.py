"""Pixel-value statistics of camera frames."""

import numpy as np


def frame_statistics(frames: np.ndarray) -> dict[str, np.ndarray]:
    """Each frame's mean, minimum, maximum and standard deviation of pixel value.

    Args:
        frames: ``(n, rows, cols)``.

    Returns:
        ``{"mean", "min", "max", "std"}``, each of length ``n``.
    """
    frames = np.asarray(frames, dtype=float)
    pixel_axes = (1, 2)
    return {
        "mean": frames.mean(axis=pixel_axes),
        "min": frames.min(axis=pixel_axes),
        "max": frames.max(axis=pixel_axes),
        "std": frames.std(axis=pixel_axes),
    }
