# Stage 2 Test30 工况审计

冻结清单、图像级真值、工单成员一致。共 30 张图，30 个 `scene_id`、30 个 `scene_group_id`，全部为 `COMPLETE`。逐图核对冻结 SHA256、原工单与目标计数，得到 15 PASS、15 FAIL。固定工单为 ID1–ID5 各 1，ID0 预期为 0。

| 工况 | 独立场景 | 占比 | PASS | FAIL |
| --- | ---: | ---: | ---: | ---: |
| Normal | 30 | 100% | 15 | 15 |
| Reflection | 0 | 0% | 0 | 0 |
| Crowded | 0 | 0% | 0 | 0 |
| Edge | 0 | 0% | 0 | 0 |
| 其他独立标注的困难条件 | 0 | 0% | 0 | 0 |

**按原标签计算的困难占比为 0/30 = 0%。** 反光可能出现在 Normal 图片中，但 Stage 2 清单没有独立 Reflection 标签，也没有可直接复用的 Reflection 分组定义。A–G 是零件配置或异常类型，不能将 D、E 等错规格用例计入困难拍摄条件。各场景类型实数为 A 15、B 3、C 3、D 3、E 3、F 2、G 1。

| 类别 | 活动标注实例 | 出现的场景 |
| --- | ---: | ---: |
| ID0 非目录件 | 9 | 8 |
| ID1 长螺钉 | 27 | 26 |
| ID2 粗螺钉 | 29 | 28 |
| ID3 细螺钉 | 28 | 27 |
| ID4 六角螺母 | 28 | 28 |
| ID5 垫圈 | 28 | 27 |

无忽略对象。30 张评估图都通过来源原图和派生图同 SHA256 的一对一核验，镜像目录不计新照片。Test30 内部无精确重复、解码像素重复、同组多图或 pHash ≤8 候选。跨区有 18 对感知近邻，Train 12、Val80 3、尺寸开发 2、旧 Reserved 1。名单见完整性报告，pHash 近邻保留相关性限制。

冻结 Baseline3 v2 原始结果为 28/30（93.33%），其中 13 正确 PASS、15 正确 FAIL、2 REVIEW、0 False PASS、0 False FAIL。该结果已用于设计，只提供 Normal 工况的历史参照。 [Stage 2 冻结清单](../../../datasets/mechanical_components_v2/manifests/stage2_test.csv) · [图像真值](../../../datasets/mechanical_components_v2/public/stage2_test/ground_truth_images.csv) · [目标标注](../../../datasets/mechanical_components_v2/public/stage2_test/ground_truth_objects.csv) · [Stage 2 原始指标](../../../results/p08_stage2_final/baseline3/metrics/summary.json)
