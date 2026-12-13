# Results

## What was measured

The notebook records only the **Mask R-CNN training loss** (sum of the RPN, box and mask
losses). It does not compute a segmentation score such as F1 or IoU, and the leaderboard score
is not in the notebook. So there is no accuracy number to report yet.

| Epoch | Train loss | Validation loss |
| --- | --- | --- |
| 1 | 0.5780 | 0.5257 |
| 2 | 0.5389 | **0.5232** |
| 3 | 0.5367 | 0.5306 |

![Training and validation loss](../assets/figures/loss-curve.png)

How to read this:

- Training loss fell by about 7 % over three epochs, most of it after the first epoch.
- Validation loss was lowest after epoch 2 and rose after epoch 3. The notebook did save an
  epoch 2 checkpoint (`mask_rcnn_epoch_2.pth`), but it predicted the test set with the epoch 3
  model, which is also what `final_mask_rcnn_model.pth` holds.
- Three epochs from a random backbone is a short run. The loss shows the model was
  learning, not that it finds forgeries well.

## Prediction on the visible test image

The only visible test image (`45.png`, a western-blot and bar-chart figure) was predicted as
**authentic**: no region scored above 0.5. Its true label is not public, so this cannot be
counted as right or wrong.

![Test image and predicted mask](../assets/figures/test-prediction.png)

A training batch with its ground-truth instance masks, for reference:

![Training batch with masks](../assets/figures/training-batch-masks.png)

## Known issues

Found while reading the notebook. Items marked *fixed* are handled in `src/forgery`; the
notebook itself is kept as it was run.

1. **Undefined function at inference.** `predict_test_images` calls `rle_encode_competition`,
   but the notebook defines `rle_encode`. It did not crash because the one visible image was
   predicted authentic. On Kaggle's hidden test set the first forged prediction would raise
   `NameError`. *Fixed:* `forgery.rle.annotation_for`.
2. **Training ran without augmentation.** Setting the validation transform on the shared
   dataset also changed it for training. *Fixed:* separate datasets in `forgery.data`.
3. **Validation updates BatchNorm.** `validate_epoch` uses `model.train()` to get losses, so
   validation images change the BatchNorm running statistics of the MobileNetV3 backbone.
4. **No segmentation metric.** Only loss is tracked. *Added:* `forgery.metrics.pixel_f1` and
   `pixel_iou` for out-of-fold or validation scoring.
5. **Resized twice and stretched.** Images go to 256 × 256, then Mask R-CNN resizes them to
   224. *Changed:* `build_light_mask_rcnn(image_size=256)`.
6. **Holes in regions are filled.** The notebook draws each contour with `fillPoly`, so a
   region with a hole becomes solid. *Fixed:* `mask_to_instances` keeps holes.
7. **No seed and no stratification.** The 90 / 10 split changes every run. *Fixed:*
   `forgery.data.split_samples` (stratified, seed 42).
8. **No pretrained backbone.** Internet was off, so the backbone started from random weights.

## Next steps

- Re-run with the fixes above, a pretrained backbone and more epochs; keep the best
  validation checkpoint.
- Report pixel F1 on the validation set and add the leaderboard score here.
- Try a resize that keeps the aspect ratio, or tiling for large figures.
