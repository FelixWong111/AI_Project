# 历史 Stage 3 独立测试集设计草案

Historical design. The current formal independent test set is [Stage3 Final38](../../../datasets/mechanical_components_v2/stage3_final/README.md). No additional test-set collection is scheduled.

此方案未采集执行。当前仓库的正式评估集为 [Stage3 Final38](../../../datasets/mechanical_components_v2/stage3_final/README.md)。

目标为 **90 张主要评估图，90 个新摆放场景组**。Stage 2 的 Normal 占比为 100%，严格同比例将得到 90 Normal、0 困难。建议给每种计划困难条件至少 3 个 PASS 和 3 个 FAIL。按三个条件各 6 个的下限分配，使剩余的 72 张为 Normal。这个下限是本轮规划决定，每组 6 张只能支持探索性分组观察。

| 工况 | Stage 2 场景及比例 | 严格同比例 90 张 | 新 Stage 3 计划 | 计划占比 | PASS / FAIL | 含 ID0 场景 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 30（100%） | 90 | 72 | 80% | 36 / 36 | 18 |
| Reflection | 0（0%） | 0 | 6 | 6.67% | 3 / 3 | 2 |
| Crowded | 0（0%） | 0 | 6 | 6.67% | 3 / 3 | 2 |
| Edge | 0（0%） | 0 | 6 | 6.67% | 3 / 3 | 2 |
| 合计 | 30 | 90 | 90 | 100% | 45 / 45 | 24 |

困难工况配额为 18/90 = 20%，比 Stage 2 增加 20 个百分点。用新集的 Normal 子集与 Stage 2 的 Normal 历史指标并列解释，主对照仍为同一批 90 张上的冻结 v2 和改进方案。困难条件单独报告分母，禁止用组间混合比例解释算法增益。主工况互斥，多重条件另记辅助字段，不重复计场景。

按固定工单将 45 个 FAIL 分配为缺件 9、多目录件 9、错规格替换 9、额外 ID0 9、混合异常 6、仅 ID0 或空台面控制 3。24 个含 ID0 场景作为目标，其中 18 个落在正常工况，三个困难工况各 2 个。使用已确认的错规格长螺钉、小垫圈及帽形螺母，平衡三种覆盖。总体 PASS/FAIL 和异常类别均以人工框及对照工单验收。

当前工作包内**可确认且可计入该新留出的场景为 0**。现有 560 张场景图均有历史划分或已使用记录，专项及标尺照片已有明确用途。未有符合条件的新来源清单或未使用证明，因此当前计划补拍 **90 个场景**。如后续交来此前独立留存的场景，须先核对保管和使用台账，并在不查看模型输出的前提下按预定工况槽位抵扣缺口。

`stage3_sampling_plan.csv` 为 90 个目标场景槽位。槽位编号供拍摄指派，实际 `scene_id` 由采集负责人按真实重新摆放记录生成。当前没有选定图像或已封存成员。 [目标场景清单](stage3_sampling_plan.csv) · [补拍计划](stage3_capture_plan.md)
