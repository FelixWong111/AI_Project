# U-Net 轮廓质量门槛校准

复用冻结 U-Net，在相同的 YOLO ROI 下比较原始人工矢量、栅格化人工 Mask 和预测 Mask。独立实验使用新的质量门控，保持原尺寸区间和 v2 全图前景复算。

- [旧门控及坐标审计](pipeline_audit.md)
- [实验报告](report.md) · [复现命令](reproduce.md)
- [开发留出验证](results/calibrated-20261206/development_validation.csv) · [全量指标统计](results/calibrated-20261206/metric_statistics.csv)
- [逐图 A/B](results/calibrated-20261206/val80/per_image_results.csv) · [九张重点图](results/calibrated-20261206/overlays)
