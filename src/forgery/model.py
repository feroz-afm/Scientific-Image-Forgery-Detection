"""Lightweight Mask R-CNN used in the notebook.

MobileNetV3-Small features, a 1x1 projection to 256 channels, one feature
map, small anchors and trimmed heads. About 11.9M parameters.
"""

from __future__ import annotations


def build_light_mask_rcnn(num_classes: int = 2, image_size: int = 256,
                          pretrained_backbone: bool = False):
    """Build the notebook's Mask R-CNN.

    ``image_size`` sets both ``min_size`` and ``max_size`` of the internal
    resize. The notebook used 224 while its data pipeline resized to 256, so
    every image was resized twice; 256 here keeps one resize.

    ``pretrained_backbone=True`` loads ImageNet weights (needs internet).
    The notebook trained from scratch because internet was off.
    """
    import torchvision
    from torch import nn
    from torchvision.models.detection import MaskRCNN
    from torchvision.models.detection.rpn import AnchorGenerator

    weights = "DEFAULT" if pretrained_backbone else None
    features = torchvision.models.mobilenet_v3_small(weights=weights).features
    backbone = nn.Sequential(features, nn.Conv2d(576, 256, kernel_size=1), nn.ReLU(inplace=True))
    backbone.out_channels = 256

    anchors = AnchorGenerator(sizes=((16, 32, 64, 128),), aspect_ratios=((0.5, 1.0, 2.0),))
    box_pool = torchvision.ops.MultiScaleRoIAlign(featmap_names=["0"], output_size=5, sampling_ratio=1)
    mask_pool = torchvision.ops.MultiScaleRoIAlign(featmap_names=["0"], output_size=10, sampling_ratio=1)

    return MaskRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchors,
        box_roi_pool=box_pool,
        mask_roi_pool=mask_pool,
        min_size=image_size,
        max_size=image_size,
        rpn_pre_nms_top_n_train=1000,
        rpn_pre_nms_top_n_test=1000,
        rpn_post_nms_top_n_train=200,
        rpn_post_nms_top_n_test=200,
        box_detections_per_img=100,
    )
