# 新 Stage 3 封存与评估协议草案

## 候选与证据

建议预注册 A 冻结 Baseline3 v2、B H3 为主对照，C H3＋P1 为具名探索性附加对照。H3 在既有 Val80 上从 v2 的 78.75% 提升到 83.75%，正确 PASS 由 23 增至 27，False PASS 均为 0、False FAIL 均为 2。P1 在 Val80 为 85.00%，较 H3 多恢复 1 张，故预先登记以核对额外收益。P2、P3 在 Val80 与 H3 同为 83.75%，本草案没有给它们设置对照槽位。Stage 2 的 93.33% 仅作为 v2 在 Normal 条件下的历史观察。此次选择未读取原 Reserved90 的模型指标、预测和失败样本。

[Val80 自动方案指标](../unet/semantic_background_subtraction/results/semantic-20261207/val80/system_regression.csv) · [Stage 2 v2 指标](../../../results/p08_stage2_final/baseline3/metrics/summary.json)

## 揭盲前冻结

1. P02 提交拍摄记录和来源照片。P03 完成标注、场景簇归并、身份及去重审计，按已确认配额生成成员。独立保管源图、主图、原始标注、工作单、场景表和条件表，写入版本、逐文件 SHA256、保管人和访问日志。P07 仅使用开发集准备运行器，P08 保管最终真值。
2. 运行前建立新集的冻结凭证，记录 Git commit、实际工作树和冻结文件哈希。无效图、缺标、路径冲突在揭盲前解决。通过预定拍摄顺序匹配槽位，保留排除日志及组关系。正式评估每个场景一张主图，完整性审核使用原始渲染方向。
3. 从发布注册表及 Val80 冻结实验核验以下上游权重。继续锁定尺寸 Interval、照明和 G01、尺度标定、外轮廓 192、孔 256、C5 参数、P1 资格和残差归属、原差分支持、ID0、计数及 PASS/FAIL/REVIEW。逐项写入配置和源码 SHA256，并先用 Val80 回归校验判定。用户尚未批准数据重建，本文件是预注册草案。

| 资源 | 现有路径 | SHA256 |
| --- | --- | --- |
| 正式 YOLO11n | `models/release/baseline3/best.pt` | `1c16259c7b18587d405171c90a749fbc7b594cabfe0bdda09ac71bef82d5867d` |
| U-Net C seed123 | `outputs/stage3/unet/runs/v002_resnet18_pretrained/seed_123/best.pt` | `961a7b5211e2f812437af57a0b08f024a65fda2e09c0b3c38b49080577c93520` |

## 固定评价口径

- 同一批工单、主图、共享 YOLO 结果和对象编号依次执行冻结 v2 与改进方案。先写只含输入 ID 和预测的原始结果，再由 P08 独立连接真值。三方案均保留原错误和 REVIEW，不用测试图做参数选择。`[1,1,1,1,1]` 为唯一共同工单，ID0 的预期数始终为零。
- 图像级主指标以全输入 Accuracy、真实 PASS/FAIL × 预测 PASS/FAIL/REVIEW/ERROR 混淆矩阵、False PASS、False FAIL、REVIEW 和覆盖率计。FAIL Precision / Recall / F1 按已裁决的 PASS/FAIL 计算供 Stage 2 对照，同报全输入 FAIL 端到端召回 `正确 FAIL / 全部真实 FAIL`，各指标注明分母。将 REVIEW 和 ERROR 保留在全输入准确率分母中。主比较 A 与 B，C 以预注册探索性对照单列。优先比较 False PASS、正确 FAIL/ID0，再比较 Accuracy、正确 PASS、覆盖率和计算代价。
- 目标级按图、按类一对一匹配，IoU ≥ 0.50，匹配优先最大数量再最大 IoU。按 ID1–ID5 统计 Precision、Recall、FP、FN、已配对框 IoU、有效目标数，并分开报告原 YOLO 与最终对象类别。ID0 同时报按类定位、跨类定位后错类、整图拦截与未判定。忽略框按预注册 P08 匹配规则处理。被判 REVIEW 的图仍纳入目标级指标，程序错误保留并记录漏检统计口径。
- 每个工况单独报告样本量、PASS/FAIL 真值分布及相同指标。Normal 分组可并列对照 Stage 2，明确为两批场景的历史对照。分组样本过小时保留整数与分母，少数病例差异不宣称为稳定改善。
- 同机、同输入、同固定预热流程，离线用已解码帧至最终裁决的同步计时，记录 median/P95、U-Net 实际触发数、模型文件大小、峰值设备内存及软件版本。GPU 峰值需标注测量口径。摄像头端到端若另测，独立记录其计时边界。报告运行时异常和覆盖率。

Stage 3 独立集一经揭盲，冻结模型的同批主对照仍可复核。再用于新一轮选择、调参或改进后，标为已消耗，后续主结论需新的独立测试场景。 [团队责任链](../../../team_plan_ai.md) · [数据完整性](stage3_data_integrity_report.md)
