# 垫圈局部几何二次核验

实验入口只接受 Train 和公开 Val，显式按模式创建实验实例。冻结 v2 的正常推理入口仍由正式注册表加载。候选配置默认关闭，实验脚本仅对 candidate 和 least-squares 在内存启用。Final 未注册本候选。

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path outputs).Path
python scripts/stage3/evaluate_washer_verification.py --split train --limit 28 --modes reference candidate least-squares
python scripts/stage3/evaluate_washer_verification.py --split validation
python scripts/stage3/summarize_washer_verification.py results/stage3/washer_verification/<Val运行目录>
python -m unittest discover -s tests -v
```

运行目录包含参数及源码 SHA、原始预测/测量/时间、P08评价及对照图。Val80 已用于前期问题诊断，结果是开发验证。测试结果与保留建议见 [experiment_report.md](experiment_report.md)。
