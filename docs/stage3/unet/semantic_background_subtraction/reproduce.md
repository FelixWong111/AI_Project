# 实验复现

从项目根目录在原 `.venv311` 执行。`semantic-20261207` 已保存为实测记录。重新复现时另取一个运行编号。

```powershell
$experiment = 'docs/stage3/unet/semantic_background_subtraction/experiment.py'
$run = 'semantic-reproduction'
.\.venv311\Scripts\python.exe -B $experiment oracle --run-id $run
.\.venv311\Scripts\python.exe -B $experiment develop --run-id $run
.\.venv311\Scripts\python.exe -B $experiment val --run-id $run
```

Oracle 使用上一轮四图的已存 Mask、业务检查记录及人工孔。`oracle.csv` 的 `original_support` 字段记录从冻结 v2 诊断恢复的形状支持。H3 的实际独立阻断由历史 H3 原因和本次完整回归确认。A164、A165 的 H3 支持分子和分母见上一轮对这两图的复核。 [原 H3 支持记录](../residual_explanation/residual_case_analysis.md)

开发阶段使用现有 Train、尺寸专项开发及回归清单。仅拟合组选择腐蚀半径和局部光照模型。`freeze.json` 记录这些选择和保护文件哈希。Val 阶段从现有 80 张工单加载，使用一次共享 YOLO 处理每张图，并复核历史 A/B 和缓存一致性。发生中断时，原命令会跳过 `val80/trace.jsonl` 中已经保存的图。已生成 `receipt.json` 的运行不能覆盖。实测运行在开发结束后补齐了 replay 与汇总代码，开发脚本原始 SHA256 和 replay 脚本 SHA256 均保存在冻结记录内。

```powershell
.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider `
  docs/stage3/unet/semantic_background_subtraction/test_semantic.py `
  docs/stage3/unet/residual_explanation/scripts/test_residual.py `
  docs/stage3/unet/inner_hole_optimization/scripts/test_inner_hole.py `
  tests/improvements/test_unet_system_ablation.py tests/improvements/test_washer_verification.py `
  tests/improvements/test_oracle_contours.py

.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider `
  tests/test_baseline3_size_integration.py tests/test_baseline3_geometry_repair.py `
  tests/test_baseline3_adapter.py tests/test_work_orders.py
```

结果存放在 `results/<run_id>/`。Oracle 和 C1–C3 叠加图左侧为 H3 原残差，右侧为排除后结果。红色代表当前剩余残差，绿色代表已排除像素，青色线代表人工孔边界。人工数据没有进入自动候选。

[实验报告](report.md) · [本轮冻结记录](results/semantic-20261207/freeze.json) · [本轮执行回执](results/semantic-20261207/val80/receipt.json)
