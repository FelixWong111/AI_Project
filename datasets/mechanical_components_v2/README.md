# Mechanical components v2

The default Stage 3 test set is [Stage3 Final38](stage3_final/README.md), using the recorded Independent Test Protocol. Training and earlier evaluation partitions retain their frozen membership.

```text
public/train/images/                 360
public/validation/images/             80
public/stage2_test/images/            30
stage3_final/images/                  38
size_special/development/           154
size_special/regression_used/        66
calibration/ruler_images/             10
```

Git tracks annotations, ground truth, manifests, class mappings, SHA256 records and configurations. Formal images are published through this GitHub repository using Git LFS. Run git lfs pull; keep these paths without renaming or resizing. Baseline3 requires the G01 background in the Train image folder.

Each public partition contains ground truth and annotation references. Fixed-order inputs are in `configs/expected_counts_{train,validation,stage2_test}.json`. Final38 uses `stage3_final/expected_counts.json`. Inference reads images and work orders. Evaluation reads the separate ground truth.

The 220 size-study photographs represent eight physical samples. The 66 regression photographs retain their recorded development use. Camera deployment requires its own valid geometry and scale. [Stage 3 results](../../results/stage3/stage3_final/20261210-seed42/report.md)
