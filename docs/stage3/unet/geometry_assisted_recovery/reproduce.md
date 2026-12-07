# 复现

从仓库根目录运行 PowerShell，使用原项目 `.venv311` 和冻结权重。指定新 run ID 可保留本次正式研究记录。前两条命令先冻结开发门槛，再进行一次 Val80 回放；其余命令复用预测与开发 Mask。每次 Val80 回放均属于历史诊断。

```powershell
$study = 'docs/stage3/unet/geometry_assisted_recovery/scripts'
$run = 'geo-recovery-reproduction'
foreach ($entry in @('develop_geometry','compare_abc','summarize_recovery','audit_representation','development_control')) {
    .\.venv311\Scripts\python.exe -B "$study/$entry.py" --run-id $run
    if ($LASTEXITCODE -ne 0) { throw "$entry failed" }
}
.\.venv311\Scripts\python.exe -B -m pytest -q -p no:cacheprovider "$study/test_recovery.py" tests/test_baseline3_geometry_repair.py tests/test_baseline3_size_integration.py tests/improvements/test_unet_system_ablation.py
```

运行结果保存在独立的 `results/<run_id>/`。复现需要尺寸专项开发缓存、几何优化 Mask 缓存、冻结 C5 偏移、原 Val80 数据和历史 YOLO 快照。开发故障注入只使用尺寸专项开发照片，不修改原始文件。独立 Test 为 `NOT_AVAILABLE`，Stage 3 封存照片不在命令读取范围。
