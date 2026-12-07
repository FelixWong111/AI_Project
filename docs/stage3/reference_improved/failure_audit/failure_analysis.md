# Stage 3 困难工况逐图故障审计

**25 张未正确裁决的困难图中，18 张主要受尺寸或几何核验阻断，6 张主要受 YOLO 输出错误阻断，1 张仅受前景残差阻断。** 125 个真值对象都有保留的类别无关一对一检测配对，IoU ≥ 0.50。主要瓶颈是检测后的可信轮廓和尺寸证据，其次是同一零件的跨类竞争框。

从原始 90 条轨迹、真值和 180 条逐方案结果复算。两方案在 Crowded 的 14 张、Edge 的 11 张错误图上逐图同判，全部为真 PASS。Normal 仅 A179 从 REVIEW 恢复为 PASS。两方案均无 False PASS。 [输入与哈希](audit_manifest.json) · [逐图根因](per_image_root_causes.csv) · [统计](failure_statistics.csv)

| 工况 | Reference 正确 / False FAIL / REVIEW | Improved 正确 / False FAIL / REVIEW |
| --- | ---: | ---: |
| Normal，30 张 | 29 / 0 / 1 | 30 / 0 / 0 |
| Crowded，30 张 | 16 / 9 / 5 | 16 / 9 / 5 |
| Edge，30 张 | 19 / 2 / 9 | 19 / 2 / 9 |
| Overall，90 张 | 64 / 11 / 15 | 65 / 11 / 14 |

## 实际调用链

1. final_pair 读入 BGR 帧，两方案共享一次 CUDA YOLO11n。按原比例缩放到模型的 640 输入，保留置信度 0.35、NMS IoU 0.50 和按类 NMS。_observations 对保留框逐个计数，框输出为原图坐标。轨迹从 NMS 后开始。 [正式入口](../run.py#L186) · [检测代码](../../../../src/models/baseline3/inference.py#L35) · [冻结参数](../../../../models/release/baseline3/detector.json)
2. v2 扩检测框 ROI 并加入同帧邻件排除区域。螺钉量头下长及外径，螺母量对边，垫片量内外圆。assess 对照冻结尺寸带和投影重复性区间。确证越界的候选暂改 ID0，临界、参考冲突或不可测记为 REVIEW。G01 前景在光照校正后检查可信支持和未解释残差，重叠量测形状可能撤销归属不清的尺寸 ID0。rejudge 按最终类目重新计数，任一 ID0 或工单数量不符触发 FAIL，其后才判 REVIEW 或 PASS。 [几何](../../../../src/models/baseline3/geometry_repair.py#L165) · [尺寸与前景](../../../../src/models/baseline3/size_repaired.py#L124) · [前景计算](../../../../src/models/baseline3/size_repaired.py#L53) · [终判](../../../../src/models/baseline3/size_candidate.py#L193)
3. H3 只在原 REVIEW、计数合规、无 ID0 且标定与背景可用时，为缺乏可信几何的螺钉或垫片请求 U-Net。垫片使用 192 外轮廓、256 内孔，内孔与外轮廓求交。实例归属、形状和冻结尺寸区间均须通过才以新轮廓同帧复算前景及终判。ID4 螺母不在替代范围，已测得但尺寸临界的目标通常没有缺测触发资格。 [触发](../../unet/geometry_assisted_recovery/scripts/recovery.py#L52) · [Mask](../../unet/residual_explanation/scripts/run_replay.py#L62) · [形状门控](../../unet/inner_hole_optimization/scripts/inner_hole.py#L66) · [接管](../../unet/geometry_assisted_recovery/scripts/compare_abc.py#L51)
4. P1 须在接受 C5 垫片支持后仍为 REVIEW 且存在残差，孔区还须归属本实例并避开邻件框。只对合格孔内剩余像素复判，并保留独立的尺寸、支持与工单阻断。 [资格](../../unet/semantic_background_subtraction/experiment.py#L135) · [孔区及复判](../../unet/semantic_background_subtraction/semantic.py#L8)

## 互斥主因

原 YOLO 计数或 ID0 若已经足以触发硬拒绝，检测错误优先。其他图按尺寸重分 ID0、缺乏可靠几何、区间临界或仅有前景残差归因。类别无关匹配先最大化有效配对数，再最大化总 IoU。额外框若仍覆盖已匹配真值且 IoU ≥ 0.50，记为重复。同一物体的多个竞争框仅计一张检测错误。

| 主因 | Crowded /14 | Edge /11 | Overall /25 |
| --- | ---: | ---: | ---: |
| 缺可信几何支持 | 5（35.7%） | 4（36.4%） | 9（36.0%） |
| 尺寸越界改 ID0 | 5（35.7%） | 0 | 5（20.0%） |
| 尺寸区间临界 | 0 | 4（36.4%） | 4（16.0%） |
| YOLO 同目标重复框 | 3（21.4%） | 2（18.2%） | 5（20.0%） |
| YOLO 定位后错类 | 1（7.1%） | 0 | 1（4.0%） |
| 仅未匹配前景 | 0 | 1（9.1%） | 1（4.0%） |

**24/25** 存在尺寸或几何异常证据，包括已被检测先行拒绝的图。**11/14** 张 REVIEW 有前景残差阻断，其中 10 张仍有独立尺寸或轮廓问题。18 张有 YOLO 框相交，已匹配框最低 IoU 为 0.511。没有真值无匹配，也没有单框与两个真值同时达到 IoU 0.50。不能仅凭框相交证明像素级合并、遮挡机制或尺寸误差由偏框造成。未确认终判逻辑错误或需要更正的标注。

## Crowded 14 张

下表与 Edge 的真值均为 PASS，两方案状态一致。d 为检测编号，毫米值为投影估计。各 JSON 保留类别及置信度、原图框、各层计数、尺寸区间、H3 事件和前景原因。

| 图 | 两方案 | 主要阻断和可核实证据 |
| --- | --- | --- |
| [H001](evidence/H001.json) | FAIL | YOLO 五类齐备。d3 外径 4.419 mm、d4 头下长 16.695 mm，重复性区间均整体低于下限，两个目录件改 ID0。 |
| [H003](evidence/H003.json) | FAIL | YOLO 五类齐备。d4 外径区间上端 4.5854 mm，略低于下限 4.5896 mm，改 ID0。另有头杆分离及外缘不足。 |
| [H006](evidence/H006.json) | REVIEW | 垫片圆边、螺杆头杆分离和外缘支持不足。H3 分别因邻件相交和框内占比不足拒绝，d1 另有长度规格参考冲突。 |
| [H007](evidence/H007.json) | FAIL | d4 头下长 11.326 mm，区间完全高于冻结上限。螺杆外缘不连续和垫片圆边不足同时存在。 |
| [H012](evidence/H012.json) | FAIL | d4 头下长 15.241 mm，远低于下限 20.900 mm，改 ID0。垫片圆边覆盖不足为次因。 |
| [H013](evidence/H013.json) | FAIL | 同一垫片的 ID5 和 ID0 竞争，额外 ID0 IoU 0.826、置信度 0.479，足以拒绝。d2 还因长度越界改 ID0，处理重复框也无法单独消除其拒绝。 |
| [H014](evidence/H014.json) | REVIEW | 五件均有框且类别正确，螺杆、垫片、螺母全部缺可信几何。四个 H3 目标中三个邻件相交，一个框内占比不足。 |
| [H015](evidence/H015.json) | FAIL | 同一粗螺钉有 ID2 和 ID3 两框，IoU 0.786/0.808，ID3 多一。另有螺杆外缘和垫片内孔歧义。 |
| [H023](evidence/H023.json) | FAIL | d4 定位到真值 ID3，IoU 0.878，输出 ID2、置信度 0.365。ID2 多一、ID3 少一。 |
| [H024](evidence/H024.json) | REVIEW | 螺杆外缘、头杆分离、螺母对边、垫片圆边不足。H3 两个邻件相交，一个框内占比不足。 |
| [H025](evidence/H025.json) | REVIEW | 螺杆外缘和垫片圆边不足，两个 H3 目标均邻件相交。 |
| [H027](evidence/H027.json) | FAIL | d0 头下长 16.248 mm，区间完全低于下限 20.900 mm，改 ID0。垫片和另一颗螺钉另有几何失败。 |
| [H030](evidence/H030.json) | REVIEW | 两颗螺钉头杆分离失败，伴外缘不足和横截面越裁剪区。H3 分别因邻件相交和轮廓缺失、碎片或退化组门控拒绝。 |
| [H031](evidence/H031.json) | FAIL | 同一垫片出现 ID5 和 ID0，IoU 0.904/0.934，ID0 置信度 0.582。五类计数正确，仍因额外 ID0 拒绝。 |

## Edge 11 张

| 图 | 两方案 | 主要阻断和可核实证据 |
| --- | --- | --- |
| [H038](evidence/H038.json) | REVIEW | 螺母对边估计 6.146 mm，重复性区间跨下限 6.297 mm。前景通过，残差 0。 |
| [H041](evidence/H041.json) | REVIEW | 螺纹外径 4.558 mm，区间跨下限 4.590 mm。44 px 总残差中，有 31 px 的独立分量达阈值，全部落在螺母真值框。两个阻断独立存在。 |
| [H053](evidence/H053.json) | REVIEW | 螺纹外径区间跨下限。前景通过，残差 0。 |
| [H055](evidence/H055.json) | FAIL | 额外 ID3 框覆盖已匹配的 ID2，IoU 0.743，多计一件。重叠量测形状令尺寸改 ID0 被撤销，额外框仍计数。 |
| [H058](evidence/H058.json) | REVIEW | 螺母直边不足，无法稳定分出六边，原前景缺该物体可信支持。 |
| [H060](evidence/H060.json) | REVIEW | 五件尺寸通过。唯一阻断为一个 70 px 分量，全部落入 ID4 框内，远离垫片孔。可见位置在螺母边缘，具体成因未确认。 |
| [H062](evidence/H062.json) | REVIEW | 螺母对边投影不对称，触发 NUT_TILT_OR_SHADOW_ASYMMETRY。倾斜和阴影无法分别验证。 |
| [H063](evidence/H063.json) | REVIEW | 同样有螺母对边投影不对称和缺可靠支持。 |
| [H064](evidence/H064.json) | REVIEW | 粗螺钉横截面采样越 ROI，H3 也在外部轮廓验证失败。螺母非平行及不对称仍独立阻断。 |
| [H065](evidence/H065.json) | FAIL | 多一个覆盖已匹配 ID2 的 ID3 框，IoU 0.762。尺寸改类因几何冲突撤销，计数仍错。 |
| [H070](evidence/H070.json) | REVIEW | 螺纹外径区间跨下限。前景通过，残差 0。 |

## H3 与 P1 的覆盖

H3 触发 6 张困难错误图，Crowded 5、Edge 1。14 个目标事件中，9 个为邻件相交，包含**所有 4 个垫片候选**。3 个事件码为 ROI_CLIPPED_OR_OUTSIDE_BOX，但其 roi_clipped 均为 false，实际框内占比分别为 0.867、0.944、0.907，低于 0.98。其余是 1 个轮廓缺失、碎片或退化组拒绝及 1 个原图螺杆横截面越 ROI。困难工况有效接管 0。其余 19 张没触发 H3，包括全部 11 张硬 FAIL，也包括已测但临界、仅缺螺母证据以及 H060 的单独前景阻断。

**现有保存证据没有确认任何困难图可由 P1 单独恢复。** Crowded 的垫片未通过归属检查，H041 与 H060 达阈值的阻断分量在 ID4 真值框，H041 还有独立尺寸阻断。其他图缺少失败孔轮廓真值，无法确认其残差来源。P1 在 90 张中资格与移除像素均为 0。

**A179 对照。** 五类检测和计数正确，原垫片椭圆退化。H3 接受有效 C5，垫片前景支持为 1,340/11,486（11.67%），残差 1,340 → 0，整图直接 PASS。没有邻件归属冲突或其他独立阻断，无需 P1。 [恢复证据](evidence/A179.json) · [恢复图](overlays/A179.jpg)

## 复现与证据缺口

从仓库根目录用 .venv311 执行本目录下的 audit.py。26 份 JSON 与 26 张对照图全部由保存结果生成，原图和 LabelMe 用逐图路径和哈希引用。残差形状来自旧冻结运行的无损 RLE。两个冻结轨迹的 90 张原始框、最终目标证据和 H3 事件逐字段一致，展示的 26 张又核对了残差面积。叠加图上排为真值、共享 YOLO、Reference 残差，下排为 Reference、Improved、Improved 残差。

未保存 NMS 前候选及被丢弃的 logits、失败 ROI 的完整 Mask、传统几何原始轮廓及光照拟合全过程。部分早退的 H3 目标没有孔质量明细。没有卡尺真值，无法确定尺寸偏差来自视角、照明、尺度、遮挡或轮廓提取，也无法确认未观测的漏检或物理合并。此批数据已揭盲，归因用于诊断。 [复现脚本](audit.py) · [哈希](audit_manifest.json) · [改进路线](optimization_roadmap.md)
