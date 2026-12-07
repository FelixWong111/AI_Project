# U-Net 辅助前景检查

**结论为 NOT_FIT。** 在九张 Val80 垫片尺寸 REVIEW 图中，严格金属 Mask 的像素覆盖约 80%，F2 和 F3 的整图放行均未恢复。正式 Baseline3 保留冻结 v2。

- [完整报告](report.md) · [正式前景调用链与流程图](foreground_trace.md) · [复现命令](reproduce.md)
- [逐图诊断](results/fg-20261206/val80/val80_case_audit.csv) · [F0–F3 结果与延迟](results/fg-20261206/val80/system_regression.csv)
- [九图证据目录](overlays) · [原图与图表档案清单](results/fg-20261206/val80/visual_manifest.csv)
