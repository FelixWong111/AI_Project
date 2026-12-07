# 原 Reserved90 构成审计

数据来自 `data/sealed/mechanical_components_v2_legacy` 的原划分、场景来源和人工真值。90 张图片的 SHA256 与冻结记录一致。90 个 `scene_id`、90 个场景组，每组一张图片。全部标注为 `COMPLETE`。

| 工况 | 场景 | 占比 | PASS | FAIL |
| --- | ---: | ---: | ---: | ---: |
| Normal | 30 | 33.33% | 15 | 15 |
| Crowded | 30 | 33.33% | 15 | 15 |
| Edge | 30 | 33.33% | 15 | 15 |
| Reflection 单列 | 0 | 0% | 0 | 0 |
| 全部 | 90 | 100% | 45 | 45 |

Crowded 和 Edge 合计 60/90（66.67%）。原清单未记录 90 个场景的 `physical_sample_id`，场景数不支持实物级独立结论。标注中 27 个 ID0 分布于 26 个场景。

与 Train360、Val80、Stage 2 Test30 的场景组 ID 交集均为 0。SHA256、解码像素哈希未检出重复。pHash ≤8 共 41 对，其中组内跨图 5 对，Train 20 对、Val80 5 对、Stage 2 1 对、尺寸开发 7 对、尺寸回归 3 对。此前原图对照确认全局摆放有变化，但 H045/H044 等包含高度相似的局部布置。既有分组和原件均保留。

这批数据已揭盲，状态为 `EXPLORATORY_ONLY`。本次只读取构成审计、人工真值和来源记录，排除其模型预测、准确率和失效案例作为候选或新样本选择依据。 [原场景及来源](../unet/reserved90_comparison/reserved_manifest_audited.csv) · [近邻记录](../unet/reserved90_comparison/near_duplicates.csv) · [数据审计](../unet/reserved90_comparison/data_audit.json)
