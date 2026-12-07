# 复现方式

在仓库根目录启动 PowerShell，使用项目现有的 `.venv311`。脚本依赖上轮的专项量测缓存、几何 Mask 缓存及 Val80 已导出的预测。复现会刷新本实验目录中的生成文件，历史实验目录保持原样。

```powershell
$studyScripts = 'docs/stage3/unet/washer_interval_optimization/scripts'
.\.venv311\Scripts\python.exe -B "$studyScripts/audit_washer_data.py"
.\.venv311\Scripts\python.exe -B "$studyScripts/run_experiment.py" fit
.\.venv311\Scripts\python.exe -B "$studyScripts/run_experiment.py" evaluate
.\.venv311\Scripts\python.exe -B "$studyScripts/evaluate_baseline3_review.py"
.\.venv311\Scripts\python.exe -B "$studyScripts/render_results.py"
.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_baseline3_geometry_repair.py tests/test_baseline3_size_integration.py tests/improvements/test_unet_system_ablation.py tests/improvements/test_washer_verification.py
```

审计阶段读取保留图以计算文件、像素和感知哈希。拟合阶段只读取开发量测缓存，先写入 `results/freeze.json`。后续两段回归检查参数哈希。系统回归使用冻结结果的逐行回放。原模型训练、摄像头测试和封存数据评估均超出本轮范围。

图表中的橙色为 ID0 错规格小垫片，绿色为 ID5。叠加示例复用几何实验图，绿色线为人工 Polygon，橙色和紫色线为预测外缘、内孔。示例包括成功量测和 ROI 外缘失败。
