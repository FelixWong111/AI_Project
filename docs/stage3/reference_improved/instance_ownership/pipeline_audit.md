# H3 实例归属调用链审计

H3 独立处理每个 YOLO ROI。它没有在两个 ROI 之间共享实例归属，所以同一个原图像素可能同时进入多个预测外轮廓。它在后续几何门控中宁可不接管，也不把邻件当作当前零件。问题在于门控把邻件的矩形框当作归属排斥区域，框内可以同时包含背景和另一个零件的可见边缘。

1. 冻结 YOLO11n 使用 640 输入、置信度 0.35、按类 NMS IoU 0.50，输出原图 xyxy 和类别。实例审计的 IoU ≥ 0.50 一对一匹配在离线评分中完成。业务运行没有真值匹配。 [YOLO 入口](../../../../src/models/baseline3/inference.py#L86) · [冻结配置](../../../../models/release/baseline3/detector.json)
2. 传统 v2 按目标框提取带邻件排除的原图 ROI，先给出量测和原业务结果。H3 只为原 REVIEW、计数合规、无 ID0、背景和标定可用且缺可靠几何的 ID1/2/3/5 提供候选。 [候选条件](../../unet/geometry_assisted_recovery/scripts/recovery.py#L52)
3. U-Net 的 ROI 先按检测框加配置比例外边距并裁到原图。长边按 192 或 256 做等比缩放，填充像素 114。RGBA 或灰度输入在公共图像加载层以 RGB 解码，推理 ROI 从 BGR 转回 RGB 并缩放到 [0,1]。二值 Mask 去 padding 后以最近邻复原至原裁剪坐标，原图归属由 ROI 的 left/top 决定。四通道是垫片外轮廓、垫片孔、螺钉外轮廓、螺钉杆。H3 采用 192 垫片外轮廓与 256 垫片孔的交集约束，螺钉两个轮廓均用 192。 [ROI](../../../../src/stage3/unet/dataset.py#L15) · [实际推理](../../unet/residual_explanation/scripts/run_replay.py#L61) · [二值化](../../unet/inner_hole_optimization/scripts/inner_hole.py#L51)
4. H3 先检查单连通轮廓、截边、至少 98% 框内轮廓（边界容差 2 px）及垫片孔的拓扑。若目标原检测框与邻件框相交，且外轮廓在邻件框内有任何像素，立即拒绝。后续测量又检查 Mask 与邻件框交集。通过后才看孔中心、面积和边界灰度对比及原几何规则。O1 的逐像素硬裁到框内是独立消融，H3 原做法是校验轮廓所有权，容许极少越框。只裁框无法解决两个框的交集。 [质量门控](../../unet/quality_gate_calibration/scripts/quality.py#L60) · [H3 孔核验](../../unet/inner_hole_optimization/scripts/inner_hole.py#L66) · [后续几何](../../unet/geometry_assisted_recovery/scripts/recovery.py#L79)
5. C5 或螺钉候选都需要在原尺寸规则及其重复性区间内通过。接管以同帧 YOLO 和原 G01 前景复算结果重新裁决，保留原有残差谱系、计数和 ID0。不得把改变原观察计数或新增 FAIL 的辅助结果保留成接管。 [尺寸检查](../../unet/geometry_assisted_recovery/scripts/recovery.py#L165) · [接管与复算](../../unet/geometry_assisted_recovery/scripts/compare_abc.py#L51) · [业务路径](../../unet/semantic_background_subtraction/experiment.py#L135)

此前 9 个邻件相交事件涉及 **4 个 ID1、1 个 ID3、4 个 ID5**，均在受支持的螺钉或垫片轮廓族内。它们有可用的预测能力，保存的早停事件不足以证明污染像素或真实遮挡边界。数据集 v002 有 147 个实例的成对 Polygon，包括 102 个螺钉族实例和 45 个垫片族实例。合法与错规格的外形共用通道。**ID4 无螺母轮廓训练标签或专用能力。ID0 没有通用分割头**，错规格螺钉或垫片 Polygon 只可在 YOLO 已给出对应族路由时作离线诊断。由检测器标为 ID0 的目标在实验仍强制保护。 [上轮逐图证据](../failure_audit/per_image_root_causes.csv) · [原始保护和哈希](../failure_audit/audit_manifest.json)
