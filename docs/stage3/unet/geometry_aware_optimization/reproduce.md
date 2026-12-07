# 复现四模块实验

从项目根目录用现有环境执行。使用尚未存在的运行编号。所有写入位于实验目录。

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path outputs).Path
$env:PYTHONUTF8 = '1'
$geometryRunId = 'geo-reproduction-01'
.venv311/Scripts/python.exe -B -u docs/stage3/unet/geometry_aware_optimization/scripts/extract.py --run-id $geometryRunId
.venv311/Scripts/python.exe -B -u docs/stage3/unet/geometry_aware_optimization/scripts/matrix.py --run-id $geometryRunId
.venv311/Scripts/python.exe -B -u docs/stage3/unet/geometry_aware_optimization/scripts/diagnose.py --run-id $geometryRunId
```

需要现有 seed123 checkpoint、冻结 dataset_v002、尺寸开发缓存和 E0/E2 系统记录。每目标只重新生成一次 Mask，矩阵从已缓存的几何候选推导。参数见 configs/experiment_protocol.json。体态不可观测只输出保持的原图投影与状态。图上绿色是人工 Polygon，橙色为外侧 Mask 与 C0 测量线，粉色为子区域 Mask，紫色为可用原图精修线。
