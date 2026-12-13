<p align="center">
  <img src="assets/banner.svg" alt="Scientific Image Forgery Detection" width="100%">
</p>

<p align="center">
  <a href="https://github.com/feroz-afm/Scientific-Image-Forgery-Detection/actions/workflows/ci.yml"><img src="https://github.com/feroz-afm/Scientific-Image-Forgery-Detection/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-Mask%20R--CNN-ee4c2c" alt="PyTorch Mask R-CNN">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

Copy-move forgery means a part of an image is copied and pasted elsewhere in the same image,
for example to duplicate cells in a microscopy figure or a band in a western blot. This project
trains a **lightweight Mask R-CNN** to find and outline those copied regions in scientific and
biomedical figures. It was built for the Kaggle competition
[Recod.AI / LUC — Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection).

## Why this matters

Published figures are evidence. When a region is cloned to fake a result, readers, reviewers
and other labs can be misled, and checking thousands of figures by eye does not scale. A model
that marks suspicious regions at pixel level can help editors and research-integrity teams
decide which figures need a closer human look. It cannot decide misconduct on its own.

## Results at a glance

| | |
| --- | --- |
| Training data | 2,377 authentic + 2,751 forged images (90 / 10 split → 4,615 / 513) |
| Model | Mask R-CNN, MobileNetV3-Small backbone from scratch, 11.9M parameters |
| Training | 3 epochs, AdamW, batch 4, 256 × 256 input |
| Loss (train / val) | 0.5780 / 0.5257 → 0.5389 / **0.5232** → 0.5367 / 0.5306 |
| Segmentation score | **Not measured yet**: the notebook tracks loss only |
| Visible test image | `45.png` predicted *authentic* (true label not public) |

<p align="center">
  <img src="assets/figures/loss-curve.png" alt="Training and validation loss" width="70%">
</p>

The loss went down, so the model was learning, but three epochs from random weights is a
short run, and there is no F1 or IoU score yet. [docs/RESULTS.md](docs/RESULTS.md) has the full
reading, including **eight issues found in the notebook**. The most serious ones: an undefined
`rle_encode_competition` call that would crash on the hidden test set, and a transform mix-up
that switched off augmentation during training.

## Method

```text
image ──► resize 256×256 + normalise ──► Mask R-CNN (MobileNetV3-Small, 1 feature map)
                                              │
                    boxes + scores + soft masks per region
                                              │
              keep score > 0.5 ─► binarise at 0.5 ─► merge ─► resize to original size
                                              │
                          empty ─► "authentic"   else ─► run-length encoding
```

1. **Targets.** Each forged mask is split into regions with OpenCV contours; every region
   bigger than 5 × 5 px is one Mask R-CNN instance. Authentic images have no instances, which
   teaches the model to stay quiet on clean figures.
2. **Model.** torchvision Mask R-CNN with a small backbone, small anchors (16–128 px) and
   trimmed heads, so it trains within Kaggle's GPU time limit.
3. **Inference.** Regions above a 0.5 score are merged into one mask and written as
   run-length pairs in column-major order.

Details: [docs/DATASET.md](docs/DATASET.md) · [docs/MODEL.md](docs/MODEL.md)

<p align="center">
  <img src="assets/figures/train-samples.png" alt="Authentic, forged and mask samples" width="85%">
  <br><em>Top: authentic. Middle: forged. Bottom: forgery masks.</em>
</p>

## Repository layout

```text
.
├── notebooks/
│   └── scientific-image-forgery-detection-mask-rcnn.ipynb   # original Kaggle run, outputs kept
├── src/forgery/
│   ├── masks.py      # binary masks, mask → instances (keeps holes), merge predictions
│   ├── rle.py        # submission encoding + decoding, "authentic" for empty masks
│   ├── metrics.py    # pixel F1 / IoU
│   ├── data.py       # dataset with separate train / val transforms, stratified split
│   └── model.py      # the lightweight Mask R-CNN
├── tests/            # pytest for masks, RLE and metrics (no GPU needed)
├── docs/             # dataset, model, results, glossary
└── assets/           # banner and figures from the notebook
```

## Quick start

```bash
git clone https://github.com/feroz-afm/Scientific-Image-Forgery-Detection.git
cd Scientific-Image-Forgery-Detection
pip install -e ".[dev]"
pytest -q
```

For training, install the extra packages (`pip install -e ".[train]"`) and open the notebook,
or use the package:

```python
from forgery.data import build_transforms, list_samples, split_samples, ForgeryDataset
from forgery.model import build_light_mask_rcnn

root = "/kaggle/input/recodai-luc-scientific-image-forgery-detection"
samples = list_samples(f"{root}/train_images/authentic", f"{root}/train_images/forged", f"{root}/train_masks")
train_s, val_s = split_samples(samples, val_fraction=0.1, seed=42)
train_tf, eval_tf = build_transforms(256)
train_ds, val_ds = ForgeryDataset(train_s, train_tf), ForgeryDataset(val_s, eval_tf)
model = build_light_mask_rcnn(image_size=256)
```

## Related work

- **Classical copy-move detection** matches repeated blocks (DCT or PCA features) or keypoints
  (SIFT, SURF) inside one image. It is fast and explainable but struggles with flat, repetitive
  textures that are common in microscopy.
- **Deep copy-move models** such as BusterNet and later two-branch networks learn to find both
  the source and the copied target region.
- **Scientific image integrity** work studies duplication in published biomedical papers and
  is why competitions like this one exist.

This project uses a general instance-segmentation model (Mask R-CNN) instead of a dedicated
copy-move network, which is simple to train but does not explicitly compare regions with each
other. That is a good direction for future work.

## Roadmap

- [ ] Re-train with the fixes in `src/forgery`, a pretrained backbone and more epochs
- [ ] Report pixel F1 on validation and add the leaderboard score
- [ ] Aspect-ratio-preserving resize or tiling for large figures
- [ ] Compare with a copy-move-specific architecture

## Author

**Md Feroz Ahmed** — CSE student, Pundra University of Science & Technology, Bogura

[Portfolio](https://feroz-portfolio-h82y.vercel.app/) ·
[LinkedIn](https://www.linkedin.com/in/md-feroz-ahmed-8126b53aa/) ·
[Kaggle](https://www.kaggle.com/mdferozahmedafm) ·
[GitHub](https://github.com/feroz-afm) ·
ferozahmedafm@gmail.com

## Acknowledgements and license

Data and task by the Recod.AI / LUC competition organisers on Kaggle; the data is not
redistributed here. Code is released under the [MIT License](LICENSE).
