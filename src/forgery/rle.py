"""Run-length encoding used for the submission file.

This follows the notebook's ``rle_encode``: the mask is flattened in
column-major (Fortran) order, starts are 1-based, and the result is a JSON
list ``[start, length, start, length, ...]``. An empty mask is written as
the string ``"authentic"``.

Check the competition's data page before submitting: if the official format
differs, change it here and the tests will show what moved.
"""

from __future__ import annotations

import json

import numpy as np

AUTHENTIC = "authentic"


def rle_encode(mask: np.ndarray) -> list[int]:
    """Encode a 2-D binary mask as ``[start, length, ...]`` (1-based)."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2-D mask, got shape {mask.shape}")
    flat = mask.astype(bool).flatten(order="F")
    padded = np.concatenate([[False], flat, [False]])
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts, ends = changes[0::2], changes[1::2]
    runs = np.empty(starts.size * 2, dtype=np.int64)
    runs[0::2] = starts + 1
    runs[1::2] = ends - starts
    return [int(v) for v in runs]


def rle_decode(runs: list[int], shape: tuple[int, int]) -> np.ndarray:
    """Turn ``[start, length, ...]`` back into a ``uint8`` mask of ``shape``."""
    if len(runs) % 2:
        raise ValueError("RLE must have an even number of values")
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for start, length in zip(runs[0::2], runs[1::2]):
        flat[start - 1:start - 1 + length] = 1
    return flat.reshape(shape, order="F")


def annotation_for(mask: np.ndarray) -> str:
    """Return the submission ``annotation`` value for one image."""
    runs = rle_encode(mask)
    return AUTHENTIC if not runs else json.dumps(runs)
