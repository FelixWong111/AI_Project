# Reference 与 Improved 复现

以下命令用于核验同一批已揭盲数据。保留本轮目录可避免覆盖冻结记录。在 `docs/stage3/` 下新建 `reference_improved_replay`，将本目录的 `run.py`、`selection_rule.md`、`audit_dataset.py` 复制到该目录，沿用仓库内现有权重、原始数据和历史审计位置。三条执行命令须按顺序运行。

```powershell
$s = 'docs/stage3/reference_improved_replay'
.\.venv311\Scripts\python.exe -B "$s/run.py" select
.\.venv311\Scripts\python.exe -B "$s/audit_dataset.py"
```

审计输出为 `PENDING_VISUAL_CHECK`。核对六张标注叠加索引和来源审计后，在新目录的 `dataset_audit_receipt.json` 中记录审阅结论。无未解决缺陷才写 `PASS_WITH_LIMITATIONS`。原始图片、标注、冻结表和副本哈希均会在最终运行校验。跨程序异常退出时只接续尚无完整推理记录的图。

```powershell
.\.venv311\Scripts\python.exe -B "$s/run.py" final
```

正式进程每帧保存 CPU 时间、RSS、PyTorch 显存峰值与预测。在并行终端，可用 `nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -lms 500` 记录全设备指标，并在正式命令结束后停止监控。结果比较以冻结 ROI、前景和工单环境为准，运行时波动应重新记录。

[Reference 冻结凭证](frozen_reference_manifest.json) · [Improved 冻结凭证](frozen_improved_manifest.json) · [核验回执](execution_receipt.json)
