"""Scientific image forgery detection helpers (Mask R-CNN pipeline)."""

from .masks import mask_to_instances, merge_instances, to_binary_mask
from .metrics import pixel_f1, pixel_iou
from .rle import AUTHENTIC, annotation_for, rle_decode, rle_encode

__all__ = [
    "AUTHENTIC",
    "annotation_for",
    "mask_to_instances",
    "merge_instances",
    "pixel_f1",
    "pixel_iou",
    "rle_decode",
    "rle_encode",
    "to_binary_mask",
]
__version__ = "0.1.0"
