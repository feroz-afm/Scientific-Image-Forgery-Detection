# Dataset

The data comes from the Kaggle competition
[Recod.AI / LUC — Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/data).
It is not stored in this repository. Download it from Kaggle and accept the competition rules first.

## What is in it

| Folder | Content | Count (from the notebook) |
| --- | --- | --- |
| `train_images/authentic/` | Figures with no manipulation | 2,377 |
| `train_images/forged/` | Figures with copy-move forgery | 2,751 |
| `train_masks/` | One `.npy` mask per forged image | 2,751 |
| `test_images/` | Images to predict | 1 visible (`45.png`); the hidden test set is used when Kaggle re-runs the notebook |
| `sample_submission.csv` | `case_id`, `annotation` | — |

Masks are `uint8` arrays that can have a channel axis, for example `(1, 512, 711)`.
Any non-zero pixel in any channel is forged. `forgery.to_binary_mask` turns them into one 2-D mask.
Authentic images have no mask file; their mask is all zeros.

The images include microscopy, western blots, gels, histology and photographs of samples:

![Authentic, forged and mask samples](../assets/figures/train-samples.png)

## Image sizes

Sizes vary a lot. A sample of 100 training images (50 authentic, 50 forged) gave:

| | Width (px) | Height (px) |
| --- | --- | --- |
| Min | 234 | 68 |
| Median | 943.5 | 512 |
| Mean | 1,085 | 665 |
| Max | 3,888 | 2,592 |

![Width and height histograms](../assets/figures/image-size-distribution.png)

Because the pipeline resizes every image to a 256 × 256 square, wide or tall figures are
stretched, and small forged regions can shrink to a few pixels.

## Submission format

Each test image gets one row: `annotation` is `authentic` when nothing is found,
otherwise a JSON list of run-length pairs `[start, length, ...]`. The notebook flattens the
mask column by column (Fortran order) with 1-based starts; `forgery.rle` does the same and
has tests that compare it with the notebook loop.
