# 复现命令

从项目根目录使用 PowerShell 及现有 `.venv311`。依赖冻结 Baseline3 v2、U-Net C seed123、公开 Train、Val80、已有 C5 偏移和历史 Val80 YOLO 快照。复现时把实验脚本和配置复制到同层新目录，旧结果和叠加图不被覆盖。

```powershell
$originalStudy = 'docs/stage3/unet/foreground_guard_optimization'
$replayStudy = "docs/stage3/unet/foreground_guard_replay_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
New-Item -ItemType Directory -Path $replayStudy | Out-Null
Copy-Item -LiteralPath "$originalStudy/scripts","$originalStudy/configs" -Destination $replayStudy -Recurse
.\.venv311\Scripts\python.exe -B "$replayStudy/scripts/run_guard_experiment.py" develop --run-id reproduction
if ($LASTEXITCODE -ne 0) { throw 'Train quality freeze failed' }
.\.venv311\Scripts\python.exe -B "$replayStudy/scripts/run_guard_experiment.py" val --run-id reproduction
if ($LASTEXITCODE -ne 0) { throw 'Frozen Val80 replay failed' }
.\.venv311\Scripts\python.exe -B "$replayStudy/scripts/summarize_guard.py" --run-id reproduction
if ($LASTEXITCODE -ne 0) { throw 'Result export failed' }
```

新目录中的 `results/reproduction/freeze.json` 记录 Train 门槛，`results/reproduction/val80/` 存逐图结果和时间。脚本只在原研究规定的 Train 与 Val80 路径读取图像。九张图的人工观察记录在 `summarize_guard.py` 中，依据随运行一起保存的局部放大图。

```powershell
.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider docs/stage3/unet/foreground_guard_optimization/scripts/test_foreground_guard.py tests/test_baseline3_geometry_repair.py tests/test_baseline3_size_integration.py tests/improvements/test_unet_system_ablation.py
```
