"""PyTorch dataset for the Recod.AI / LUC forgery data.

Fixes compared with the notebook:

* train and validation get their own dataset objects, so setting the
  validation transform no longer switches off augmentation for training;
* the split is stratified on authentic / forged and uses a fixed seed.
"""

from __future__ import annotations

import os

import numpy as np

from .masks import mask_to_instances, to_binary_mask

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def list_samples(authentic_dir: str, forged_dir: str, masks_dir: str) -> list[dict]:
    """List every training image with its mask path and label."""
    samples = []
    for folder, forged in ((authentic_dir, False), (forged_dir, True)):
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith(IMAGE_EXTS):
                continue
            stem = os.path.splitext(name)[0]
            samples.append({
                "image_path": os.path.join(folder, name),
                "mask_path": os.path.join(masks_dir, f"{stem}.npy"),
                "is_forged": forged,
                "image_id": stem,
            })
    return samples


def split_samples(samples: list[dict], val_fraction: float = 0.1, seed: int = 42):
    """Stratified train / validation split on the ``is_forged`` label."""
    from sklearn.model_selection import train_test_split

    labels = [s["is_forged"] for s in samples]
    return train_test_split(samples, test_size=val_fraction, stratify=labels, random_state=seed)


class ForgeryDataset:
    """Returns ``(image_tensor, target_dict)`` pairs for torchvision Mask R-CNN."""

    def __init__(self, samples: list[dict], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        import torch
        from PIL import Image

        sample = self.samples[idx]
        image = np.array(Image.open(sample["image_path"]).convert("RGB"))
        if sample["is_forged"] and os.path.exists(sample["mask_path"]):
            mask = to_binary_mask(np.load(sample["mask_path"]))
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        if image.shape[:2] != mask.shape:
            raise ValueError(f"{sample['image_id']}: image {image.shape[:2]} vs mask {mask.shape}")

        out = self.transform(image=image, mask=mask)
        image_t, mask_np = out["image"], np.asarray(out["mask"], dtype=np.uint8)

        boxes, masks = mask_to_instances(mask_np)
        boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
        target = {
            "boxes": boxes_t,
            "labels": torch.ones(len(boxes), dtype=torch.int64),
            "masks": torch.as_tensor(masks, dtype=torch.uint8),
            "image_id": torch.tensor([idx]),
            "area": (boxes_t[:, 3] - boxes_t[:, 1]) * (boxes_t[:, 2] - boxes_t[:, 0]),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }
        return image_t, target


def build_transforms(size: int = 256):
    """Albumentations pipelines for training and evaluation."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    norm = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    train = A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        norm,
        ToTensorV2(),
    ])
    evaluate = A.Compose([A.Resize(size, size), norm, ToTensorV2()])
    return train, evaluate
