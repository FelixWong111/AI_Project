# Baseline3 原始几何证据、前景与业务裁决

注册表的 Baseline3 bridge 指向 `size_repaired:create_backend`。该后端沿用已冻结的 YOLO 权重和策略。入口由 P07 bridge 校验，照片坐标仍用原图宽高。几何路径在原图上以目标框为中心取 ROI，扩边为框最大边的 35%，最少 24 px，邻框提供实例隔离线索。

1. `geometry_repair.measure_object` 在隔离 ROI 内比较暗部轮廓和闭合观测边缘。螺钉测头下起点、末端及多截面外包络，垫片测嵌套的内外椭圆，螺母测对边。尺度沿用冻结标定约 35.758446 px/mm。外轮廓不闭合、内孔不明确、椭圆退化、螺杆边缘支持不连续、端点歧义或轴尺寸越界都可能使几何测量无结果。
2. `process_observations` 仅将 `MEASURED_CANDIDATE` 的轮廓由 ROI 平移回原图，交给 `foreground_conservation` 的 `supports[detection_id]`。没有可信几何时会同时失去原尺寸证据及目标在前景中的几何支持。成功量测仍可能因区间临界留下尺寸 REVIEW。
3. `DevelopmentForeground` 与 G01 背景在 756×1008 灰度上拟合光照差。在 YOLO 框外取样建立二次多项式，扣除后以灰度差 40 分割，做 3×3 开闭。v2 用已测轮廓的凸包与 7×7 膨胀覆盖已识别前景。原算法小于 3% 的几何支持观测、超过较小支持 35% 的形状重叠、至少 30 像素的未解释连通分量、背景前景比例超过 0.45 都可阻止 PASS。框只是关联和光照拟合的约束。
4. `rejudge` 根据分类、计数与未解决的检查结果裁决。ID0、可靠尺寸拒识和数量不符优先 FAIL。没有硬失败时，未解释前景、尺寸不可靠、设备标定不匹配及检测数量上限均可独立触发 REVIEW。已测量也可能在只有一个尺寸临界时进入 REVIEW，例如 Val80 的 H039、H040。

```mermaid
flowchart TD
  Y[冻结 YOLO 原图框与类别] --> G[原图 ROI 内的传统轮廓和尺寸]
  G -->|可靠| S[按 detection_id 登记几何支持]
  G -->|失败| M[尺寸 REVIEW 和缺失支持]
  M -. 实验 B/C .-> U[冻结 U-Net ROI 与轮廓]
  U -->|拓扑归属及尺寸通过| S
  U -->|证据不足| M
  S --> F[原 v2 光照差分和全图残差]
  M --> F
  F --> D[原工单与尺寸裁决]
  D -->|ID0 或缺件多件等硬条件| N[FAIL]
  D -->|其他证据不足| R[REVIEW]
  D -->|所有业务检查通过| P[PASS]
```

实验通过 `measurement_cache` 将新量测、原图支持和原 detection_id 送回 `process_observations`。新的垫片支持表示有内孔的环形，沿用原膨胀核但限制在框内，排除邻框及孔部。其他实例的几何支持和全部原差分前景照常计算。对原有合格残差分量，剩余总面积仍达 30 像素时继续阻断。实验运行断言替换前后的原差分 Mask 逐像素一致。

此前 E3 曾给局部前景加 U-Net 正像素及外轮廓凸包，尺寸未恢复。F2/F3 在已有差分后解释局部残差，并使用冻结差分覆盖率作质量门槛，解释 80.06% 仍没有整图变化。本轮门控分别检查轮廓拓扑、形状、尺寸和邻件归属。原差分覆盖只进入原前景检查，避免将正常金属的低反差误当作分割失败。

[注册桥](../../../../src/p07_bridge.py) · [冻结几何](../../../../src/models/baseline3/geometry_repair.py) · [v2 支持与残差](../../../../src/models/baseline3/size_repaired.py) · [光照和裁决](../../../../src/models/baseline3/size_candidate.py) · [完整前景追踪](../foreground_guard_optimization/foreground_trace.md) · [独立适配器](scripts/recovery.py)
