# U-Net 几何证据辅助恢复

**结论为 NOT_FIT。正式 Baseline3 保留冻结 v2。** 原前景检查可以接收 U-Net 生成的真实几何支持。开发故障注入的四颗螺钉均恢复判定。自然 Val80 中没有目标通过全部接管条件，A/B/C 均为 78.75%。

- [研究报告与九张诊断图](report.md)
- [真实调用链](pipeline_trace.md)
- [复现命令](reproduce.md)
- [逐图 A/B/C](results/geo-recovery-20261206/val80/per_image_results.csv) · [开发故障注入](results/geo-recovery-20261206/development_injected_control.csv)
