# Baseline3 人工轮廓 Oracle

**研究诊断 `ORACLE_SUPPORTED`。自动候选 `NOT_RUN`。Stage 3 封存测试 `NOT_RUN`。**

在冻结 v2 的 Val80 中，人工尺寸与局部前景联合替换恢复 9 张真实 PASS，同时新增 1 张 False FAIL。全输入正确率从 63/80 升至 71/80。这是对已诊断的 15 张图提供人工证据后的 Val80 反事实对照。

| 资料 | 内容 |
| --- | --- |
| [标注验收](annotation_audit.md) | 稿件、坐标系、完整性、E04 排除原因 |
| [实验报告](oracle_report.md) | 复现、控制变量、完整 Val80 对照和边界根因 |
| [下一阶段研究建议](research_recommendation.md) | 自动化路线、标注与物理测量需求 |
| [变更清单](change_manifest.json) | 新增路径、保护状态、复现命令 |
| [回退说明](rollback.md) | 仅清理本次新增文件 |
| [实验产物](../../../results/stage3/geometry_oracle/20261130-224428-1c3ef98f/) | 逐图逐目标 CSV、原始诊断、评估、掩膜和叠加图 |
| [原生参考复跑](../../../outputs/stage3_geometry_oracle_reference/baseline3-20261130-223436-844944/) | 真实 YOLO 和完整 v2、计时与 P08 评价 |

从仓库根目录使用现有 Windows `.venv311` 运行。第一条命令输出一个新的 Val80 参考目录，第二条命令传入该目录。两个程序均保留已有运行结果。需在本地按现有目录保存已使用的 Val80、交付任务包和 P03 回传 JSON。

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path outputs).Path
$env:PYTHONIOENCODING = 'utf-8'
.venv311/Scripts/python.exe -B -u p08_run.py --evaluation-config datasets/mechanical_components_v2/configs/validation.json --model baseline3 --record-timing --output outputs/stage3_geometry_oracle_reference
.venv311/Scripts/python.exe -B -u scripts/stage3/evaluate_geometry_oracle.py --reference-run outputs/stage3_geometry_oracle_reference/baseline3-20261130-223436-844944
.venv311/Scripts/python.exe -B -m unittest discover -s tests -v
```

实验脚本仅接受专用目录中使用公共 Val80 生成的参考运行，并与历史冻结预测进行逐行校验。正式 Baseline3 入口维持冻结版本。
