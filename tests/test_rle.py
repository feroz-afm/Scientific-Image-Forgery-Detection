import json

import numpy as np
import pytest

from forgery.rle import AUTHENTIC, annotation_for, rle_decode, rle_encode


def notebook_rle(mask):
    """The loop from the original notebook, kept as a reference."""
    flat = mask.astype(bool).T.flatten()
    runs, prev = [], -2
    for b in np.where(flat)[0]:
        if b > prev + 1:
            runs.extend([b + 1, 0])
        runs[-1] += 1
        prev = b
    return [int(x) for x in runs]


def test_empty_mask_is_authentic():
    mask = np.zeros((4, 5), dtype=np.uint8)
    assert rle_encode(mask) == []
    assert annotation_for(mask) == AUTHENTIC


def test_column_major_order():
    mask = np.zeros((3, 3), dtype=np.uint8)
    mask[0, 1] = mask[1, 1] = 1  # second column, rows 0-1 -> flat 3, 4
    assert rle_encode(mask) == [4, 2]


def test_matches_notebook_loop():
    rng = np.random.default_rng(0)
    for _ in range(20):
        mask = (rng.random((17, 23)) > 0.7).astype(np.uint8)
        assert rle_encode(mask) == notebook_rle(mask)


def test_round_trip():
    rng = np.random.default_rng(1)
    mask = (rng.random((40, 31)) > 0.5).astype(np.uint8)
    assert np.array_equal(rle_decode(rle_encode(mask), mask.shape), mask)


def test_annotation_is_json_list():
    mask = np.zeros((2, 2), dtype=np.uint8)
    mask[1, 1] = 1
    assert json.loads(annotation_for(mask)) == [4, 1]


def test_rejects_3d():
    with pytest.raises(ValueError):
        rle_encode(np.zeros((1, 2, 2)))
