# 复现公称尺寸核验

在仓库根目录使用现有 Windows `.venv311`。选择未使用的运行编号。命令会写入独立输出目录。

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path outputs).Path
$env:PYTHONUTF8 = '1'
$nominalRunId = 'nominal-reproduction-01'
.venv311/Scripts/python.exe -B -u docs/stage3/unet/nominal_spec_validation/measure_seeds.py --run-id $nominalRunId
.venv311/Scripts/python.exe -B -u docs/stage3/unet/nominal_spec_validation/analyze.py --run-id $nominalRunId
```

seed123 与 v2 原始测量来自上轮 154/66 尺寸可行性缓存。复现入口真实加载 seed42 和 seed3407，在 112 张目标专项开发视图中沿用旧目标框，缺框的视图保留为失败记录。公称尺寸校核读取完整原始量测，统计范围包含原 interval 的超限目标。脚本另复用 v002 Val20 的三种子像素结果、Val80 系统消融结果和 S2 结果。

输出目录的 provenance.json 保存三种子 checkpoint SHA256、实际配置、原始尺寸缓存 SHA256、正式文件校验和运行环境。用于量测的 U-Net 参数沿用 192×192、18% ROI padding、0.5 Mask 阈值。投影尺度沿用冻结标尺。两条命令均无训练环节。摄像头实测、实物卡尺误差、独立余留集评价和新 interval 拟合均不属于这次复现。
