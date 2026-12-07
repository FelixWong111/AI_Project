# Improved Model 重新选型

**冻结 H3＋P1 作为本轮 Improved，冻结 Baseline3 v2 作为 Reference。** 两个候选来源各运行一次固定的验证或探索比较。排名规则在运行前保存。H3＋P1 在两个来源累计正确裁决 96 张，H3、P2、P3 各 95 张，192 px 质量校准候选 93 张，v2 为 91 张。入围方案在两批上均保持了 v2 的 False PASS、正确 FAIL 及 ID0 正确拒识数。P1 因 Val80 多 1 张正确 PASS 获选。Stage 2 上所有候选逐图判定一致。

| 冻结候选 | Val80 Accuracy | Val80 正确 PASS / REVIEW | Stage 2 Accuracy | Stage 2 正确 PASS / REVIEW |
| --- | ---: | ---: | ---: | ---: |
| v2 | 78.75% | 23 / 15 | 93.33% | 13 / 2 |
| H3 | 83.75% | 27 / 11 | 93.33% | 13 / 2 |
| H3＋P1 | **85.00%** | **28 / 10** | 93.33% | 13 / 2 |
| H3＋P2 | 83.75% | 27 / 11 | 93.33% | 13 / 2 |
| H3＋P3 | 83.75% | 27 / 11 | 93.33% | 13 / 2 |
| 192 px 质量校准备用 | 81.25% | 25 / 13 | 93.33% | 13 / 2 |

Val80 每方案 40 正确 FAIL、0 False PASS、2 False FAIL，ID0 正确定位并拒识 25/25。Stage 2 每方案 15 正确 FAIL、0 False PASS、0 False FAIL，ID0 正确定位并拒识 9/9。六方案五类目标及计数结果在两个来源内分别一致，五类向量准确率为 73/80 和 29/30。H3＋P1 的 Val80 Median/P95 为 304.68/432.07 ms，Stage 2 为 295.24/396.58 ms。Stage 2 只有 Normal，无法给困难工况上的排序证据。192 px 备用分支的计时使用同一探索程序扣除额外 256 px 前向，仍可能包含共享阶段的余量。选型在正确裁决数上已分出顺序。

早期 E1/E2/E3/E4、S2、区间复核和残差扩张候选也做过历史筛查。E1/E2、E4、S2 的已有 Val80 表现低于 v2。E3、尺寸区间影子复核、前景守卫和早期几何接管均没有优于 H3 的 Val80 系统结果。它们保留各自历史结果，本轮不把诊断型或低表现版本送入 Stage 2 再比较。人工 Oracle 需要人工输入，退出自动化选型。

对 A–E 的 Val80 状态及剩余残差逐图核验，与此前真实验证记录一致。Stage 2 的 A 逐图状态与 P08 发布记录一致。原 Reserved90 预测、指标和推荐结论均未读取或输入排名。本轮冻结只承诺已登记的配对实验。

[预定排名规则](selection_rule.md) · [候选原始指标](candidate_comparison.csv) · [目标指标](candidate_object_metrics.csv) · [计数指标](candidate_counting_metrics.csv) · [Reference 冻结凭证](frozen_reference_manifest.json) · [Improved 冻结凭证](frozen_improved_manifest.json)
