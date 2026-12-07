# 旧轮廓门控与统一表示审计

旧拟合在 `develop_geometry.py` 的 `legal_shape_rows` 直接向 `descriptors` 传入原图级人工矢量点和人工框。旧预测在 `recovery.py` 的 `geometry_evidence` 对 U-Net 二值 Mask 提取轮廓，再用 YOLO 框计算相同特征。两路使用了不同的框来源与几何表示。旧 `descriptors` 计算外轮廓占框面积、子轮廓与外轮廓的面积比、轴对齐包围框长宽比和凸实度。凸实度为轮廓面积除以该轮廓凸包面积。

`dataset.py` 的 `Roi.from_box` 以框最大边的 18% 扩边并截到原图，按最长边缩放到 192，保持像素中心关系并对称填充。RGB 图像使用 INTER_AREA 和 114 填充。模型以 sigmoid ≥0.5 二值化四通道输出。标注使用 `target_masks` 的 1/16 像素精度 OpenCV 多边形填充、矩阵有效窗口及子通道包含规则。两套独立通道均使用同一个 `Roi.unletterbox` 去填充并 INTER_NEAREST 恢复到原 ROI。预测二值化作用于概率，人工标签本身是 0/1。旧门槛拟合未执行这段统一处理。

预测两通道需各有一个前景连通分量。垫片内孔必须被外轮廓覆盖且外侧至少留一像素，后续外缘检测框 ±2 px 归属比例须达到 98%，轮廓不可触及 ROI 边界。轮廓由 `largest_outline` 取外部轮廓与最大面积实例，少于 5 点或 16 px² 判退化，多轮廓时最大轮廓不足总面积 95% 判碎裂。随后执行椭圆轴比、拟合残差、内外径比和孔中心偏移检查，螺钉检查不少于 60 条双边截面并要求宽度离散比低于 30%。旧代码再执行四个矢量指标的按类门槛、螺杆包含、邻框隔离、原尺寸区间及轮廓不确定度检查。

九张旧重点图的外圈凸实度约 0.980–0.985，均低于旧 ID5 下界 0.999659。A067、A091、A136、A164、A165、A207、A208 还超过旧孔面积比上界 0.133993。旧审计已将同一人工轮廓经 192 栅格化后复现到约 0.982–0.985，提示面积比例也应在同一坐标和栅格口径下比较。现有 ROI 的浮点投影和逆投影互逆，离散量化会影响边缘，训练标签掩模会裁至有效内容。统一实验保留边界触碰检查，并另外记录标注 ROI 截断和预测 ROI 截断，用同一框分开分析错框、量化与预测误差。

[旧冻结阈值](../geometry_assisted_recovery/results/geo-recovery-20261206/freeze.json) · [旧拒绝明细](../geometry_assisted_recovery/results/geo-recovery-20261206/val80/nine_measurement_values.csv) · [旧门控](../geometry_assisted_recovery/scripts/recovery.py:79) · [旧矢量拟合](../geometry_assisted_recovery/scripts/develop_geometry.py:24) · [ROI 与栅格化](../../../../src/stage3/unet/dataset.py:15) · [U-Net 二值化](../../../../src/stage3/unet/model.py:58) · [预测与轮廓检查](../../../../src/improvements/unet_system_ablation.py:57) · [前景实验](../foreground_guard_optimization/report.md) · [几何组合](../geometry_aware_optimization/report.md)
