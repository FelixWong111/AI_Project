# 历史 Reserved90 对照复测｜2026-12-10

本目录为历史结果归档。当前默认评估及正式报告见 [Stage3 Final38](../../../results/stage3/stage3_final/20261210-seed42/report.md)。

## Dataset

本地 HEAD 与 GitHub `p07/system-integration` 均为 `d3c819f1616496bc5e6d0acd5b39e43795ccaa2b`。最新可评分版本是 12 月 7 日由 Reserved90 原始数据重建的固定清单。新采独立测试集目录只有设计与采集槽位，当前工作区未发现后续成员清单或冻结凭证。本次对已揭盲的固定清单重新推理，沿用全部成员，不据历史结果增删图片。原 Reserved90 曾用于多方案比较与后续故障审计。选型记录声明只使用 Val80 和 Stage 2 Test30，旧 Reserved90 输出未纳入排序。本次验收属于已揭盲复测，无法独立确认新场景泛化。

| 工况 | 图像 | 账面场景组 | 比例 | 真值 PASS / FAIL | ID0 场景 / 实例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal | 30 | 30 | 33.33% | 15 / 15 | 9 / 10 |
| Crowded | 30 | 30 | 33.33% | 15 / 15 | 8 / 8 |
| Edge | 30 | 30 | 33.33% | 15 / 15 | 9 / 9 |
| 总计 | 90 | 90 | 100% | 45 / 45 | 26 / 27 |

458 个框的 ID0–ID5 支持量依次为 27、82、90、89、85、85。固定工单为 ID1–ID5 各 1、ID0 为 0。原始清单及真值通过冻结 SHA256 复核，逐图从对象真值重新计算 PASS/FAIL，全数一致。原审计核对了 LabelMe、YOLO 框和 CSV，未发现缺图、缺框、字节或像素完全重复、已知分组交叉。两张图的 ID0 缺细分规格文字，类别和框齐备。41 对历史感知近邻涉及 Train、Val、Stage 2、尺寸专项及组内，原审计记录布局差异，采集序列和实物身份仍不完整。90 是按原 scene_id 定义的数量。 [清单](stage3_manifest.csv) · [原审计凭证](dataset_audit_receipt.json) · [场景限制](../../../docs/stage3/reference_improved/scene_independence_audit.md)

## Models and protocol

Reference 走冻结 Baseline3 v2，Improved 使用同帧 YOLO 和原几何后处理，再应用冻结 H3 和 P1。YOLO 用 640 输入、置信度 0.35、按类 NMS IoU 0.50。H3 仅为符合条件的几何证据不足目标复核，使用 192 px 外轮廓与 256 px 垫片孔。P1 仅在符合条件的残差及可信孔支持存在时进入孔内排除。共享 35.758446 px/mm、3024×4032 原采集配置、G01 前景参考和原尺寸区间。ID0 和工单 FAIL 优先，未解决的证据缺口保留 REVIEW。O1–O4 未接入。尺寸区间与测量策略保留其开发限定。 [Reference 冻结](frozen_reference_manifest.json) · [Improved 冻结](frozen_improved_manifest.json) · [运行入口](run.py)

重新从存档逐图预测与真值核对，Val80 为 Reference 63/80、H3 67/80、H3＋P1 68/80。Stage 2 Test30 三者均为 28/30。O1–O4 的另一次 Val80 回归以 H3 为对照，五种方法均为 67/80。 [选型原表](candidate_comparison.csv) · [实例归属回归](../../../docs/stage3/reference_improved/instance_ownership/system_regression.csv)

## Results

| 工况 | N | Reference | Improved | 差值 |
| --- | ---: | ---: | ---: | ---: |
| Overall | 90 | 64/90，71.11% | 65/90，72.22% | +1.11 pp |
| Normal | 30 | 29/30，96.67% | 30/30，100.00% | +3.33 pp |
| Crowded | 30 | 16/30，53.33% | 16/30，53.33% | 0 pp |
| Edge | 30 | 19/30，63.33% | 19/30，63.33% | 0 pp |

| 指标 | Reference | Improved |
| --- | ---: | ---: |
| Correct PASS / Correct FAIL | 19 / 45 | 20 / 45 |
| False PASS / False FAIL / REVIEW / ERROR | 0 / 11 / 15 / 0 | 0 / 11 / 14 / 0 |
| 覆盖率 | 83.33% | 84.44% |
| 已判定准确率 | 85.33% | 85.53% |
| FAIL Precision / Recall / F1 | 80.36% / 100% / 89.11% | 80.36% / 100% / 89.11% |
| 五类计数向量正确 | 71/90 | 71/90 |
| Offline Median / P95 | 842.95 / 1127.49 ms | 847.33 / 1157.33 ms |

全输入准确率以 90 张为分母，REVIEW / ERROR 均无正确分。已判定指标仅在 PASS/FAIL 输出上计算，覆盖率同时报告。FAIL Recall 使用全部真 FAIL。两方案逐图框、类别、计数相同。目标级使用同类框一对一匹配，IoU ≥ 0.50。ID0 均为 TP 27、FP 20、FN 0，其中 18 个未匹配 ID0 框可与合法件框匹配，另 2 个无此类匹配。含真实 ID0 的 26 个场景全部判 FAIL，0 场景误放。原评分器另有先跨类匹配再检查预测类别的诊断列，得 26/27。正式目标级表采用同类匹配的 27/27。各工况五类计数向量正确为 Normal 30/30、Crowded 13/30、Edge 28/30。ID0–ID5 Count MAE 为 0.2222、0.0889、0.0667、0.1111、0、0。 [核心指标](metrics_summary.csv) · [按类别及工况的检测指标](object_detection_metrics.csv) · [计数指标](counting_metrics.csv)

## Improvements and remaining failures

A179.jpg 是唯一裁决变化，Normal、真值 PASS。Reference 垫片拟合退化，前景还有 1340 px。H3 成功提供该垫片几何证据，其业务使用外径与内径投影估计分别为 15.285 和 5.300 mm，通过冻结区间并在原前景复算后降为 0 px，REVIEW 恢复 PASS。这些是照片投影估算。全批 H3 触发 7 张，P1 执行及排除均为零。既存 Val80 消融中，H3 相比 v2 新增 4 张正确 PASS，P1 额外恢复 A067（排除 19 px）。Stage 2 两模块均未改变裁决。

仍有 Crowded 9 False FAIL、5 REVIEW，Edge 2 False FAIL、9 REVIEW。复测的状态、理由、对象和剩余残差逐图与旧故障审计对应。25 个错误的互斥主要原因包括几何支持失败 9、尺寸临界 4、尺寸重判 ID0 5、重复检测 5、类别混淆 1、仅前景残差 1。没有原正确转错误、False FAIL 转正确 PASS、或单独的目标框及计数变化。 [逐图证据](paired_cases.csv) · [改进图](overlays/A179.jpg) · [此前故障归因](../../../docs/stage3/reference_improved/failure_audit/failure_statistics.csv)

## Runtime and recommendation

离线 Median 差 +4.38 ms，P95 差 +29.84 ms。RTX 4060 Laptop GPU、Python 3.11.14、PyTorch 2.7.1+cu126、OpenCV 4.10.0。YOLO 共用一次同步前向计时。两方案分别累加真实执行的基线后处理和各自辅助步骤。计时包含图像预处理前向、几何、前景和裁决，排除解码、权重加载、导出、相机及 GUI。此运行以配对流程共用 YOLO 及基线阶段，无法给出两套独立进程的资源差。配对 RSS 峰值 1555.93 MiB，CUDA 分配峰值 80.61 MiB，缓存保留峰值 94 MiB，逐图配对 CPU 时间中位数 765.63 ms。没有此次的全机 CPU/GPU 利用率采样。权重共用 YOLO 约 5.49 MB，Improved 另用约 14.63 MB U-Net。 [环境凭证](execution_receipt.json) · [导出与资源记录](export_receipt.json)

建议以 H3＋P1 作为已冻结的 Stage 3 研究交付候选，并在报告中给出实际增加的一张 Normal 正确放行。困难工况、ID0 定位及计数均无改善，P1 激活时的误放风险也未由此次复测覆盖。仓库原始事前最小收益和 P95 允许增量为 NOT_VERIFIED，无法判定达到团队原有效性门槛。正式 Final 集成验收仍缺独立困难场景、有效实机标定和摄像头端到端证据。 [决策记录缺项](../../../review/decision_stage2.md)

## P08 复跑

从项目根目录执行。复制项是冻结输入及相同脚本，目录必须新建。运行前准备清单对应原图、标注、G01 和两份冻结权重。推理入口重查冻结输入，成功后导出原始表和逐图证据。

```powershell
$source = 'archive/experiments/stage3_reserved90_rerun_20261210'
$run = 'docs/stage3/reference_improved_independent_rerun'
New-Item -ItemType Directory -Path $run -ErrorAction Stop
$audit = Get-Content -LiteralPath "$source/dataset_audit_receipt.json" -Raw -Encoding utf8 | ConvertFrom-Json
$inputs = @('run.py','export.py','selection_rule.md','frozen_reference_manifest.json','frozen_improved_manifest.json','candidate_comparison.csv','candidate_object_metrics.csv','candidate_counting_metrics.csv','dataset_audit_receipt.json','stage3_manifest.csv','ground_truth_images.csv','ground_truth_objects.csv')
foreach ($name in ($inputs + @($audit.output_hashes.PSObject.Properties.Name) | Sort-Object -Unique)) {
    Copy-Item -LiteralPath "$source/$name" -Destination $run -ErrorAction Stop
}
.\.venv311\Scripts\python.exe -B "$run/run.py" final
.\.venv311\Scripts\python.exe -B "$run/export.py"
```

报告第 7 节取冻结凭证及逐图改进，第 8 节取完整指标和运行代价，第 10 节保留无困难工况收益、已揭盲和实机验收限制。两套原始预测各含 [Reference](reference) 与 [Improved](improved) 下的 images.csv、objects.csv、counts.csv。完整中间证据保存在 stage3_inference_trace.jsonl。
