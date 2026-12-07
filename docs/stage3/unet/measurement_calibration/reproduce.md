# 复现量测校准研究

从项目根目录执行。运行编号应使用新名称。命令输出独立的 CSV、图表、复现配置哈希和冻结权重哈希。

```powershell
$env:PYTHONUTF8 = '1'
.venv311/Scripts/python.exe -B -u docs/stage3/unet/measurement_calibration/run.py --run-id calibration-reproduction-01
```

依赖现有 nominal-spec 缓存、冻结 dataset_v002、尺寸专项开发与保留场景记录及 Val80 系统消融结果。拟合只使用 32 张中合法目标的 Polygon 关联记录，按维度对公称参考拟合。部署配置、权重和保留集均不在写入范围。首次执行发现历史缓存把诊断字段保存为 quality，完成显式转换后重新分析。保留首次不完整目录与最终已验收目录。
