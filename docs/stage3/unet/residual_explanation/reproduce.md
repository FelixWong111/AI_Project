# 复现

在仓库根目录用 PowerShell 和现有 `.venv311` 运行。使用新的 run ID 避免覆盖本次记录。开发拟合只读 public Train 和尺寸专项开发图，Val80 在门槛冻结后只回放一次。2×2 共享同帧的冻结 YOLO、新模型权重、192 外轮廓、192/256 内孔及工单。

```powershell
$study = 'docs/stage3/unet/residual_explanation/scripts'
$run = 'residual-reproduction'
foreach ($entry in @('development_gate','run_replay','summarize')) {
    .\.venv311\Scripts\python.exe -B "$study/$entry.py" --run-id $run
    if ($LASTEXITCODE -ne 0) { throw "$entry failed" }
}
.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider "$study/test_residual.py" docs/stage3/unet/geometry_assisted_recovery/scripts/test_recovery.py docs/stage3/unet/quality_gate_calibration/scripts/test_quality.py tests/test_baseline3_size_integration.py
```

结果在 `results/<run_id>/`。四张诊断图各有带 SHA256 的原始 JPEG、G01、差分图、原前景、原始 v2 与 H3 残差，以及 R0–R4 的解释、剩余、规则 ID 图。原图副本仅用于本地测量审计。导出的 A/B/C 时延不含读盘及图像保存。
