"""Mask helpers for copy-move forgery segmentation.

The competition stores masks as ``.npy`` arrays that may have a channel
axis, for example ``(1, 512, 711)``. These helpers turn them into a single
binary mask and split that mask into per-region instances for Mask R-CNN.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_binary_mask(mask: np.ndarray, max_channels: int = 10) -> np.ndarray:
    """Collapse a 2-D or 3-D mask into one ``uint8`` mask of 0s and 1s.

    A 3-D mask is treated as channels-first when the first axis is small
    (``<= max_channels``) and as channels-last when the last axis is small.
    Any non-zero value in any channel counts as forged.
    """
    mask = np.asarray(mask)
    if mask.ndim == 3:
        if mask.shape[0] <= max_channels:
            mask = np.any(mask, axis=0)
        elif mask.shape[-1] <= max_channels:
            mask = np.any(mask, axis=-1)
        else:
            raise ValueError(f"Ambiguous 3-D mask shape: {mask.shape}")
    elif mask.ndim != 2:
        raise ValueError(f"Expected a 2-D or 3-D mask, got shape {mask.shape}")
    return (mask > 0).astype(np.uint8)


def mask_to_instances(
    mask: np.ndarray, min_size: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Split a binary mask into boxes and per-region masks.

    Each external contour becomes one instance. Regions whose bounding box is
    narrower or shorter than ``min_size`` pixels are dropped, as in the
    notebook (``w > 5 and h > 5``).

    Returns ``boxes`` with shape ``(N, 4)`` as ``x1, y1, x2, y2`` and
    ``masks`` with shape ``(N, H, W)``. Holes inside a region are kept by
    filling the contour and then intersecting with the original mask.
    """
    mask = to_binary_mask(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes, instances = [], []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < min_size or h < min_size:
            continue
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [contour], -1, 1, thickness=cv2.FILLED)
        boxes.append([x, y, x + w, y + h])
        instances.append(filled & mask)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, *mask.shape), dtype=np.uint8)
    return np.asarray(boxes, dtype=np.float32), np.stack(instances).astype(np.uint8)


def merge_instances(masks: np.ndarray, scores: np.ndarray, score_threshold: float = 0.5,
                    pixel_threshold: float = 0.5) -> np.ndarray:
    """Merge soft instance masks ``(N, H, W)`` into one binary mask.

    Only instances with ``score > score_threshold`` are used, and each soft
    mask is binarised at ``pixel_threshold``. This mirrors the notebook's
    inference step.
    """
    masks = np.asarray(masks)
    scores = np.asarray(scores)
    if masks.ndim == 4:  # (N, 1, H, W) from torchvision
        masks = masks[:, 0]
    keep = scores > score_threshold
    if masks.shape[0] == 0 or not keep.any():
        return np.zeros(masks.shape[1:], dtype=np.uint8)
    return np.any(masks[keep] > pixel_threshold, axis=0).astype(np.uint8)
