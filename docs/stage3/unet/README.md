# Stage 3 ROI U-Net 复现索引

本候选仅在独立 Python 脚本运行。正式 Baseline3 使用冻结 v2。检查点、日志、可视化和原始回传数据均在本地。

```text
data/stage3/unet/
  dataset_v002/                      当前训练数据
    annotations/                     合并 LabelMe JSON
    accepted/                        正式开发图路径、有效框、Polygon 与来源
    splits/split_v002/               冻结 Train127 / Val20
    excluded/                        隔离记录
  dataset_v001/                      Pilot 历史数据与冻结划分
  archive/                           历史回传 ZIP、候选清单及按原路径检索索引
config/improvements/unet_pilot.json   固定训练及 ROI 设置
src/stage3/unet/                     验收、Mask 及 ROI、模型、评价度量
scripts/stage3/unet/                 接入、分组、训练、评价、分组交叉验证
tests/test_stage3_unet.py             专项测试
outputs/stage3/unet/runs/             权重、曲线、逐目标指标与可视化
```

## 当前训练入口

从仓库根目录执行。ROI 和 Mask 根据正式开发图及接受清单在内存中生成。指定 `dataset_v002` 时自动解析 `split_v002`。下面是后续训练入口，本轮整理没有执行训练。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.venv311/Scripts/python.exe -B scripts/stage3/unet/train.py --dataset data/stage3/unet/dataset_v002 --config config/improvements/unet_pilot.json --output outputs/stage3/unet/runs/v002_next
```

训练中断时，以原配置和数据版本并指定同一输出目录运行 `train.py --resume`。检查点保存数据与配置 SHA256、优化器及随机数状态。交叉验证可用 `run_cv.py --resume` 从未完成折继续。配置 `encoder=resnet18` 时可传已有本地 encoder state_dict 路径，当前实测基于 `tiny` 从头训练。

## Pilot 与历史来源

历史 Pilot 的实例清单、划分、配置和权重保留原哈希。需要在将来复评 Pilot 时，评价命令可从运行记录识别历史数据版本，或显式指定 `--dataset data/stage3/unet/dataset_v001 --split-version split_v001`，并指定新的输出目录。

旧清单中的原路径作为溯源键保留，可在 `archive/path_index.json` 查对应 ZIP 成员或正式源图恢复方法。用 `scripts.stage3.unet.archive_annotation_handoffs.archived_bytes` 按原路径取回文件并校验 SHA256。归档保留三个原回传的完整内容。历史交付 ZIP 以成员内容保全。旧任务查阅和重新生成用归档，训练与评价加载无需展开归档。

## 本轮证据

- [标注返工单](../../../data/stage3/unet/dataset_v001/annotation_audit.md) · [逐目标验收 CSV](../../../data/stage3/unet/dataset_v001/annotation_audit.csv)
- [划分审计](../../../data/stage3/unet/dataset_v001/splits/split_v001/split_summary.json) · [保护记录](../../../outputs/stage3/unet/protection_and_split_receipt.json)
- [训练结果](experiment_report.md) · [最佳权重](../../../outputs/stage3/unet/runs/pilot_v001/best.pt) · [完整训练日志](../../../outputs/stage3/unet/runs/pilot_v001/epochs.csv)
- [全部图例与评价](../../../outputs/stage3/unet/runs/pilot_v001/evaluation_verified/) · [软件测试](../../../outputs/stage3/unet/software_tests_verified.log)

