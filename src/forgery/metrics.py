"""Pixel-level metrics for predicted forgery masks.

The notebook only tracked the Mask R-CNN loss. These give a number you can
report: F1 (same as Dice for binary masks) and IoU, with sensible values
for the empty-mask case of authentic images.
"""

from __future__ import annotations

import numpy as np


def _counts(pred: np.ndarray, truth: np.ndarray) -> tuple[int, int, int]:
    pred = np.asarray(pred).astype(bool)
    truth = np.asarray(truth).astype(bool)
    if pred.shape != truth.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {truth.shape}")
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    return tp, fp, fn


def pixel_f1(pred: np.ndarray, truth: np.ndarray) -> float:
    """F1 over pixels. Both masks empty (correct "authentic") gives 1.0."""
    tp, fp, fn = _counts(pred, truth)
    if tp + fp + fn == 0:
        return 1.0
    return 2 * tp / (2 * tp + fp + fn)


def pixel_iou(pred: np.ndarray, truth: np.ndarray) -> float:
    """Intersection over union. Both masks empty gives 1.0."""
    tp, fp, fn = _counts(pred, truth)
    if tp + fp + fn == 0:
        return 1.0
    return tp / (tp + fp + fn)
