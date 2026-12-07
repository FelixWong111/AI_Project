# Baseline3 REVIEW 诊断

分析范围为公开 Val80、历史开发/回归及既有 Stage 2 Test30 结果。封存 Stage 3 不参与。正式模型及配置保持冻结。

在项目根目录执行：

```powershell
python p08_run.py --evaluation-config datasets/mechanical_components_v2/configs/validation.json --model baseline3 --record-timing --output outputs/stage3_review_diagnosis
python tools/stage3_review_audit.py outputs/stage3_review_diagnosis/<新运行目录名>
```

实际运行 ID 为 baseline3-20261130-153421-709014。输出中的 command.json、predictions/ 和 evaluation/ 保存完整原始证据。脚本只汇总指定 Val 运行，不驱动推理；可视化只读取明确的公开 Val 样例。绿色框为 GT，青色框为原 YOLO，橙线为 v2 实际测量线，完整尺寸和规格见 object_diagnostics.csv。该导出不保留原 mask 或轮廓，当前没有人工关键点。诊断中引用的毫米是 provisional。
