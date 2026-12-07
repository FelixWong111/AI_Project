# 复现

从仓库根目录启动 PowerShell，使用现有 `.venv311`、冻结 YOLO 和 U-Net C seed123。先完成开发样本对照和冻结，再运行一次 Val80 历史回放。每次使用独立的 run ID。

```powershell
$study = 'docs/stage3/unet/quality_gate_calibration/scripts'
$run = 'calibrated-reproduction'
foreach ($entry in @('develop','replay','summarize')) {
    .\.venv311\Scripts\python.exe -B "$study/$entry.py" --run-id $run
    if ($LASTEXITCODE -ne 0) { throw "$entry failed" }
}
.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider "$study/test_quality.py" docs/stage3/unet/geometry_assisted_recovery/scripts/test_recovery.py tests/test_baseline3_geometry_repair.py tests/test_baseline3_size_integration.py
```

产物位于 `results/<run_id>/`。开发阶段只允许 public Train 和尺寸专项开发图，沿用已冻结的场景、实物及 pHash 分组。验证指标与旧阶段的冻结权重共享；本轮开发留出只针对质量门槛。八份匹配到 Val80 的人工轮廓只在冻结后生成对照。H018 没有垫片 Polygon，留空标记。辅助延迟从解码帧以后测量，不含读盘、图表导出及 GUI。
