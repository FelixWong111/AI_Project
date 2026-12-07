# 几何辅助前景残差解释

**结论为 RESIDUAL_SOURCE_IDENTIFIED、INSUFFICIENT_NATURAL_ANOMALY_DATA、NOT_FIT。** 四张图的主要剩余残差落入人工内孔。R1–R4 有把保护范围错误解释为金属的风险，系统选择 R0，继续保持 83.75% Accuracy。正式 Baseline3 保留冻结 v2。

| 验收项 | 结论 |
| --- | --- |
| RESIDUAL_SOURCE_IDENTIFIED | 四图 245 个剩余像素中，225 在人工孔内，18 在人工外圈之外，2 在人工金属。 |
| RESIDUAL_EXPLANATION_VALIDATED | 未通过，候选在开发拟合中侵入人工孔或异常候选框。 |
| NEIGHBOR_SEPARATION_IMPROVED | 未实现可信分界，H018 的 5,194 个重叠像素维持未分配。 |
| SYSTEM_RECOVERY_EFFECTIVE | 本轮新增恢复为 0，保留原 H3 四次恢复。 |
| LATENCY_OPTIMIZED | 只验证前景复算子阶段加速，完整辅助 P95 上升。 |
| INSUFFICIENT_NATURAL_ANOMALY_DATA | 留出有已检测的额外候选，未发现已确认自然漏件。 |
| NOT_FIT | 不接入新的残差解释规则。 |

53 项软件测试通过，受保护哈希一致，Stage 3 Reserved90 保持封存，独立 Test 为 NOT_AVAILABLE。

[调用链](pipeline_audit.md) · [四张图残差](residual_case_analysis.md) · [R0–R4](method_comparison.md) · [H018](h018_separation.md) · [2×2 消融](ablation_report.md) · [整图结果](system_regression.md) · [延迟](latency_report.md) · [复现](reproduce.md)
