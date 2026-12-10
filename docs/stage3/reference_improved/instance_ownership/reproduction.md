# 实例归属实验复现

在项目根目录运行。为保留本次记录，复现时在同级新建目录并复制下列脚本和协议。开发命令生成冻结凭证后再执行 Val80。整个流程使用已有权重。

```powershell
$from = 'docs/stage3/reference_improved/instance_ownership'
$to = 'docs/stage3/reference_improved/instance_ownership_reproduction'
New-Item -ItemType Directory -Path $to
Copy-Item -LiteralPath "$from/run.py","$from/ownership.py","$from/test_ownership.py","$from/pair_audit.py","$from/verify.py","$from/experiment_protocol.md" -Destination $to
.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider "$to/test_ownership.py"
.\.venv311\Scripts\python.exe -B "$to/run.py" develop
.\.venv311\Scripts\python.exe -B "$to/pair_audit.py"
.\.venv311\Scripts\python.exe -B "$to/run.py" val
.\.venv311\Scripts\python.exe -B "$to/verify.py"
```

开发阶段只读取公共 Train、尺寸专项开发、v002 原成对 Polygon 及已保存的检测结果。Val80 阶段只运行冻结图片，每张图共享一次 YOLO。最终 Stage 3 图片及模型预测不会用于此实验。紫色表示在两个或多个 ROI 之间未获得明确归属的像素，其他颜色表示各方法的实例轮廓。没有 Polygon 的检测保持相应缺失标记。物理量测栏保留 NOT_AVAILABLE。

[协议](experiment_protocol.md) · [实现](ownership.py) · [开发冻结](freeze.json) · [Val80 复核](val_receipt.json)
