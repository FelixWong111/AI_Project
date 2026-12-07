# 复现

从仓库根目录启动 PowerShell，使用已有的 `.venv311`。开发阶段沿用 dataset_v002 Train 内原先冻结的拟合和留出组。只有开发条件满足时才会运行 A/B/C 回归；诊断脚本不参与门槛或参数选择。

```powershell
$study = 'docs/stage3/unet/inner_hole_optimization/scripts'
$run = 'holes-reproduction'
foreach ($entry in @('development','system_replay','diagnostic','summarize')) {
    .\.venv311\Scripts\python.exe -B "$study/$entry.py" --run-id $run
    if ($LASTEXITCODE -ne 0) { throw "$entry failed" }
}
.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider "$study/test_inner_hole.py" docs/stage3/unet/quality_gate_calibration/scripts/test_quality.py docs/stage3/unet/geometry_assisted_recovery/scripts/test_recovery.py
```

输出在 `results/<run_id>/`。每次使用新的 run ID。统一开发对比使用同一真实 YOLO 目标，并保留对齐人工 Mask 与所有预测指标。公开 Val80 仅供冻结后回归和病例说明。Stage 3 Reserved90 保持封存。
