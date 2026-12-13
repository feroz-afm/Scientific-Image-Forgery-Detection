# Model

The notebook trains a small **Mask R-CNN** (torchvision) to find and outline copied regions.
Mask R-CNN predicts a box, a score and a mask for each region; the masks above a score of
0.5 are merged into one forgery mask per image.

## Architecture

| Part | Setting |
| --- | --- |
| Backbone | MobileNetV3-Small features, **random init** (`pretrained=False`; the Kaggle run had internet off) |
| Neck | 1 × 1 conv 576 → 256 channels + ReLU, one feature map (no FPN) |
| Anchors | sizes 16, 32, 64, 128; aspect ratios 0.5, 1, 2 |
| RoI pooling | boxes 5 × 5, masks 10 × 10, sampling ratio 1 |
| Proposals | 1,000 before NMS, 200 after (train and test) |
| Internal resize | `min_size = max_size = 224` |
| Classes | 2 (background, forged) |
| Parameters | 11,917,928 |

`forgery.model.build_light_mask_rcnn` rebuilds the same network. Its default
`image_size=256` matches the data pipeline, so images are resized once instead of twice
(256 → 224), and `pretrained_backbone=True` can load ImageNet weights when internet is on.

## Training setup (as run in the notebook)

| Setting | Value |
| --- | --- |
| Split | `random_split` 90 / 10 → 4,615 train, 513 validation, no seed |
| Input | resize to 256 × 256, ImageNet normalisation |
| Augmentation | horizontal flip, vertical flip, random 90° rotation (see the note below) |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 |
| Scheduler | StepLR, step 5, gamma 0.1 (never fires in 3 epochs) |
| Batch size | 4 |
| Epochs | 3, about 5 minutes each on a Kaggle GPU |

Training targets: every forged mask is split into regions with `cv2.findContours`; each
region larger than 5 × 5 px becomes one instance. Authentic images get no instances.

**Note:** the notebook sets `val_dataset.dataset.transform = val_transform` after
`random_split`. Both subsets share one dataset object, so this also replaced the training
transform: training actually ran **without augmentation**. `forgery.data` builds separate
datasets for train and validation to avoid this. More in [RESULTS.md](RESULTS.md#known-issues).
