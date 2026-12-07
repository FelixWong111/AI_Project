# 复现 Reserved90 五方案比较

本目录保存 2026-12-07 的正式候选对照。Reserved90 的样本和真值已经揭盲，复现仅用于核对既有结果。原始图像和标注继续放在 `data/sealed/mechanical_components_v2_legacy/`，历史清单中的旧根路径按原目录结构解析到这里。

## 核对已有结果

以下命令从已保存的推理轨迹重新生成统计表，无须再次运行模型。

```powershell
$src = 'docs/stage3/unet/reserved90_comparison'
.\.venv311\Scripts\python.exe -B "$src/score.py"
```

`inference_trace.jsonl` 包含每张图共享的 YOLO、尺寸、质量、支持率、判定和残差记录。原 v2、H3 残差及候选移除区域使用行优先顺序无损保存。每个区域含 `shape` 和 `runs`，`runs` 的两行依次是起始像素索引和连续像素数。`per_image_results.csv` 将五种状态和证据并列。`cross_comparison.csv` 可直接按 `changed` 和 `errors` 筛选。 [原始逐图结果](per_image_results.csv)

## 核对执行顺序

原运行在读取真值前由 `audit.py` 写出独占冻结凭证。`audit_schema.py` 核对实际条件清单的成员，将真值表的 `normal`、`edge` 和 `crowded` 映射到历史记账使用的 `stage3_` 前缀。该修正发生在第一轮审计的条件命名检查后，首个模型调用前。五方案及冻结凭证保持原值。感知哈希近邻需完成视觉复核，结论记录于 `near_review.json`。随后 Val80 复现检查才会放行 Reserved90 推理。

如需独立复现到新目录，复制该近邻复核的判读依据并核对新审计输出。新的 `near_review.json` 必须记录实际 `data_audit.json` 的 SHA256 和确认的同场景重复数量。

```powershell
$src = 'docs/stage3/unet/reserved90_comparison'
$repro = Join-Path $src 'reproduction'
.\.venv311\Scripts\python.exe -B -c "from pathlib import Path; import sys; sys.path.insert(0, sys.argv[1]); from audit import freeze; freeze(Path(sys.argv[2]))" $src $repro
.\.venv311\Scripts\python.exe -B "$src/audit_schema.py" --out $repro
```

完成近邻复核后执行以下命令。

```powershell
.\.venv311\Scripts\python.exe -B "$src/compare.py" preflight --out $repro
.\.venv311\Scripts\python.exe -B "$src/compare.py" run --out $repro
.\.venv311\Scripts\python.exe -B "$src/score.py" --out $repro
.\.venv311\Scripts\python.exe -B "$src/safety.py" --out $repro
```

测试中断后可用同一 `run` 命令接续已有完整 JSONL 行。正式记录生成验收回执后会拒绝重新推理。安全审查图含原图局部，由 `.gitignore` 留在本地。

视觉核对孔区后，在新目录记录 `safety_review.json`，然后执行下列命令写出测试和保护回执。

```powershell
.\.venv311\Scripts\python.exe -B "$src/verify.py" --out $repro
```

```powershell
.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider `
    "$src/test_comparison.py" `
    docs/stage3/unet/semantic_background_subtraction/test_semantic.py `
    docs/stage3/unet/residual_explanation/scripts/test_residual.py `
    docs/stage3/unet/inner_hole_optimization/scripts/test_inner_hole.py `
    tests/test_baseline3_size_integration.py tests/test_baseline3_geometry_repair.py `
    tests/test_baseline3_adapter.py tests/test_work_orders.py
```

[冻结凭证](frozen_candidate_manifest.json) · [Val80 复现记录](val80_preflight.json) · [本轮报告](report.md)
