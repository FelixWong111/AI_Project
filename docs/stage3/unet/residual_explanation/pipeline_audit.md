# 残差输入与冻结调用链

P07 注册桥调用冻结 v2。YOLO 在原图返回框、类别和置信度。传统几何在原图 ROI 估计尺寸并将可信轮廓投回原图，H3 只替代原 REVIEW 中缺失的可靠垫片几何。H3 使用 192 外轮廓、256 内孔、原 C5 尺寸区间和同一标定。

背景模型为公开 Train 的 G01。前景计算分辨率为 **756×1008**。在 YOLO 框加 5 像素屏蔽带之外，每 8 像素取样拟合二次光照差。扣除光照后对灰度绝对差使用 **40** 的阈值，应用 **3×3 开、闭运算**。P06 按连通分量与检测框关联，背景异常上限 45%。v2 再由各可信轮廓构造形状支持，使用 **7×7 膨胀**，以全图前景减支持并集得到残差。H3 环形支持在膨胀时依旧排除内孔、邻框及框外。残差以 **8 连通、至少 30 像素**触发复核。H3 也保留原分量剩余总面积至少 30 像素时的阻断，防止大分量切碎后被漏掉。

可信形状的差分支持低于 **3%**、两种可信形状重叠过多或前景背景无效，可单独阻止放行。最终裁决由冻结 v2 的父类重算，ID0 与任意工单数量不符优先 FAIL。残差实验仅复核 B 的前景残差，保留原差分、原尺寸、原归属和其他失败原因。

本轮保存两个参照。A 原始 v2 残差用于诊断先前缺失的几何支持。B 的 H3 残差是 R0–R4 公平对照的原始输入。分区恒等式和是否转为 PASS 均按 B 的输入核算。

[原前景实现和参数](../foreground_guard_optimization/foreground_trace.md) · [原几何与裁决](../geometry_assisted_recovery/pipeline_trace.md) · [上一轮 H3 对照](../inner_hole_optimization/system_regression.md) · [轮廓门槛](../quality_gate_calibration/report.md) · [内孔诊断](../inner_hole_optimization/diagnosis.md) · [H0–H5](../inner_hole_optimization/method_comparison.md) · [此前延迟](../inner_hole_optimization/latency_report.md)
