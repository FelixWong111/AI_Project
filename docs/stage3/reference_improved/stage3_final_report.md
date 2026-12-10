# Stage 3 Reference vs Improved 最终对照

Current Stage 3 delivery uses Final38, Frozen Baseline3 v2 and H3 + P1. Independent Test Protocol and formal offline evaluation are COMPLETED. [Results, figures and output handoff](../../../results/stage3/stage3_final/20261210-seed42/report.md).

**Reference 为冻结 Baseline3 v2，Improved 为 H3＋P1。** 两者在原 Reserved90 的复测准确率为 **71.11%（64/90）** 和 **72.22%（65/90）**。唯一变化是普通工况 A179 从 REVIEW 恢复为正确 PASS，来自 H3 的垫片几何证据。P1 在这批场景零触发。该结果显示完整候选的一次放行改善，P1 的额外价值和困难工况改善仍缺直接证据。

## 证据边界

Val80 为开发与验证证据，Stage 2 Test30 为探索性方案比较。两批均在本轮重跑冻结候选，按事先登记的异常保护和正确裁决数选出 H3＋P1，冻结之后才运行原 Reserved90。选型使用 Val80 的 85.00% 与 Stage 2 的 93.33%，未把旧 Reserved90 准确率、逐图状态或推荐结论纳入选择。原 Reserved90 曾执行比较并揭盲。本轮使用全部 90 张及未改的原真值进行最终配对复测，结果不构成全新盲测。

选型完成后校验了旧五方案冻结表中 170 项代码、模型、配置和历史输入文件 SHA256，全部一致。当前 Git HEAD 为 `718fe4f732797c7396bd6b3eb1014bb3eae13016`，研究模块作为本地文件按 SHA256 钉住。未见旧 Reserved90 结果后发生模型、阈值或推理代码修改的证据。完整人员访问、非版本化决策历史无法由文件哈希确定。原数据的近邻和局部布置关联限制见场景审计。

[选型与原始指标](candidate_selection.md) · [场景与数据报告](stage3_dataset_report.md) · [实验环境和执行回执](execution_receipt.json)

## 图像级评价

| 方案 | Accuracy / Balanced Accuracy | PASS P/R/F1 | FAIL P/R/F1 | False PASS | False FAIL | REVIEW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 71.11% / 71.11% | 1.000 / 0.422 / 0.594 | 0.804 / 1.000 / 0.891 | 0 | 11 | 15 |
| Improved | 72.22% / 72.22% | 1.000 / 0.444 / 0.615 | 0.804 / 1.000 / 0.891 | 0 | 11 | 14 |

| 方案 | 真值 | 预测 PASS | 预测 FAIL | 预测 REVIEW | 预测 ERROR |
| --- | --- | ---: | ---: | ---: | ---: |
| Reference | PASS | 19 | 11 | 15 | 0 |
| Reference | FAIL | 0 | 45 | 0 | 0 |
| Improved | PASS | 20 | 11 | 14 | 0 |
| Improved | FAIL | 0 | 45 | 0 | 0 |

Accuracy 及各类 Recall 包含全体真值场景，REVIEW 在混淆矩阵单列。Balanced Accuracy 为两个类 Recall 的均值。本批每类 45 张，两种准确率数值相同。False FAIL 是真 PASS 被判 FAIL，REVIEW 不计入 False FAIL。

| 工况 | 场景 | Reference Accuracy | Improved Accuracy | 正确 PASS | REVIEW |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 30 | 96.67% | 100.00% | 14 → 15 | 1 → 0 |
| Crowded | 30 | 53.33% | 53.33% | 1 → 1 | 5 → 5 |
| Edge | 30 | 63.33% | 63.33% | 4 → 4 | 9 → 9 |

每个工况的 15 张真 FAIL 均拦截。全 90 张没有正确判定退化，也没有新增 False PASS 或 False FAIL。 [总体指标](stage3_metrics.csv) · [分工况指标](condition_comparison.csv) · [逐图结果](per_image_results.csv) · [失败分析](failure_analysis.md)

## 目标和计数

IoU ≥ 0.50 按图、按类一对一匹配，优先最大匹配数，再最大匹配总 IoU。匹配包含 REVIEW 图。两方案全部目标指标相同。

| ID | Support | TP | FP | FN | Precision | Recall | F1 | 匹配框平均 IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 27 | 27 | 20 | 0 | 0.574 | 1.000 | 0.730 | 0.801 |
| 1 | 82 | 74 | 0 | 8 | 1.000 | 0.902 | 0.949 | 0.827 |
| 2 | 90 | 86 | 2 | 4 | 0.977 | 0.956 | 0.966 | 0.790 |
| 3 | 89 | 85 | 6 | 4 | 0.934 | 0.955 | 0.944 | 0.782 |
| 4 | 85 | 84 | 1 | 1 | 0.988 | 0.988 | 0.988 | 0.743 |
| 5 | 85 | 85 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.827 |

ID0 按类匹配 27/27。另用不看预测类别的定位匹配检查竞争框，26/27 的首选匹配是 ID0 且整图 FAIL。区别发生在 H132，两个预测框覆盖同一帽形螺母，最高 IoU 框为 ID2（0.880），次高有 ID0（0.784）。26 张含 ID0 场景全部 FAIL。五类 Exact Count Vector Accuracy 为 **71/90（78.89%）**，ID1–ID5 的 Count MAE 分别为 **0.089、0.067、0.111、0、0**，ID0 Count MAE **0.222**。两方案一致。

[目标指标及分组](object_detection_metrics.csv) · [计数及分组](counting_metrics.csv)

## 运行代价与结论

RTX 4060 Laptop GPU 上，Reference 的离线 Median/P95 为 **281.42/370.06 ms**，Improved 为 **284.38/390.18 ms**。Median 增加 2.96 ms，P95 增加 20.12 ms。58 项专项回归测试通过。当前支持保留 H3＋P1 作为按验证结果冻结的改进候选，并如实提交这次复测。困难工况、P1 实际激活时的误放风险以及更新模型的泛化仍待独立验证。正式 Baseline3 v2 保持原冻结状态。 [运行代价](latency_report.md) · [复现](reproduction.md)
