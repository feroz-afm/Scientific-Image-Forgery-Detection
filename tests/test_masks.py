import numpy as np
import pytest

from forgery.masks import mask_to_instances, merge_instances, to_binary_mask
from forgery.metrics import pixel_f1, pixel_iou


def test_channels_first_mask_is_collapsed():
    mask = np.zeros((2, 5, 6), dtype=np.uint8)
    mask[0, 0, 0] = 1
    mask[1, 4, 5] = 255
    out = to_binary_mask(mask)
    assert out.shape == (5, 6)
    assert out.sum() == 2 and out.max() == 1


def test_channels_last_mask_is_collapsed():
    mask = np.zeros((20, 30, 1), dtype=np.uint8)
    mask[3, 4, 0] = 1
    assert to_binary_mask(mask).shape == (20, 30)


def test_ambiguous_mask_raises():
    with pytest.raises(ValueError):
        to_binary_mask(np.zeros((20, 30, 40)))


def test_two_regions_give_two_instances():
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[5:15, 5:20] = 1
    mask[30:45, 30:40] = 1
    boxes, masks = mask_to_instances(mask)
    assert len(boxes) == 2 and masks.shape == (2, 50, 50)
    assert masks.sum() == mask.sum()


def test_small_regions_are_dropped():
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[2:5, 2:5] = 1
    boxes, masks = mask_to_instances(mask)
    assert boxes.shape == (0, 4) and masks.shape == (0, 30, 30)


def test_hole_is_kept_empty():
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:35, 5:35] = 1
    mask[15:25, 15:25] = 0
    _, masks = mask_to_instances(mask)
    assert masks[0, 20, 20] == 0
    assert masks.sum() == mask.sum()


def test_merge_uses_score_threshold():
    soft = np.zeros((2, 1, 4, 4), dtype=np.float32)
    soft[0, 0, 0, 0] = 0.9
    soft[1, 0, 3, 3] = 0.9
    merged = merge_instances(soft, np.array([0.8, 0.2]))
    assert merged[0, 0] == 1 and merged[3, 3] == 0


def test_merge_no_detections_is_empty():
    merged = merge_instances(np.zeros((0, 1, 4, 4)), np.zeros(0))
    assert merged.shape == (4, 4) and merged.sum() == 0


def test_metrics():
    truth = np.zeros((4, 4), dtype=np.uint8)
    truth[0, :2] = 1
    pred = np.zeros_like(truth)
    pred[0, 1:3] = 1
    assert pixel_iou(pred, truth) == pytest.approx(1 / 3)
    assert pixel_f1(pred, truth) == pytest.approx(0.5)
    empty = np.zeros_like(truth)
    assert pixel_f1(empty, empty) == 1.0 and pixel_iou(empty, empty) == 1.0
