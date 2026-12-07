# 冻结 Baseline3 v2 前景检查调用链

注册表 `config/model_registry.json` 的 Baseline3 bridge 指向 `src.models.baseline3.size_repaired:create_backend`。`src/p07_bridge.py` 校验模型及工单，随后调用 `RepairedSizeBackend.infer`。后端先执行冻结 YOLO，再在 `process_observations` 内对原图 ROI 测量零件，最后调用前景检查及父类 `rejudge`。原图尺寸用于确认标定输入，现场视野兼容性仍需实机确认。

```mermaid
flowchart TD
  A[冻结 YOLO] --> B[原图 ROI 几何尺寸及测量质量]
  B --> C[DevelopmentForeground / G01 背景 / 756×1008]
  C --> D[多项式光照拟合与差分 / P06 关联诊断]
  D --> E[冻结 v2 基于几何形状重建支持区]
  E --> F[全图剩余连通分量与检测目标支持检查]
  F --> G[rejudge 汇总原类别、数量和检查证据]
  G -->|ID0 或数量不符或确认失败| H[FAIL]
  G -->|无硬失败但仍有不确定性| I[REVIEW]
  G -->|必要证据完整| J[PASS]
```

## 背景、局部关联和全图残差

1. `DevelopmentForeground.process` 将画面和 Train 空台面 G01 缩为 756×1008 灰度。它在 YOLO 框外加 5 个缩小像素的屏蔽带之外采样，每 8 像素按 `1,x,y,x²,xy,y²` 拟合光照差，最多四轮鲁棒裁剪。拟合点不足或发散时返回失败理由。
2. `ForegroundAssociator.process` 对校正后的背景差做阈值和开闭运算，找 8 连通分量，并检查 YOLO 框与分量的重叠关系、合并、边缘、重复框和背景是否变化。框用于拟合屏蔽和关联诊断。P06 的候选计数随结果保留作诊断。
3. v2 的 `foreground_conservation` 独立重建同一差分 Mask。每个可信 ROI 测量轮廓栅格化为填充凸包，扩大 3 个缩小像素后并入支持区。全图残差是差分前景减去所有已测支持区的并集，因此可以同时存在于 YOLO 框内、框边和框外。
4. 无可信轮廓、几何区域内有效前景少于 3%、相邻几何支持重叠超过较小支持区的 35%、残差分量至少 30 像素或背景不可信都会阻止放行。无法覆盖的区域保留作疑似额外前景。v2 填充整条外轮廓的凸包时，原来已测垫片的内孔也可能落入旧支持区；本轮不扩大这一做法。

| 冻结参数 | 值或方法 |
| --- | --- |
| 参考背景 | Train G01.jpg |
| 光照差分阈值 | 灰度绝对差 ≥40 |
| 形态学 | 3×3 先开后闭 |
| 需检查的残差面积 | ≥30 缩小像素，8 连通 |
| 前景比例的背景异常上限 | 0.45 |
| P06 关联比例 / 重复框 IoU | 0.25 / 0.80 |
| v2 形状外扩 | 3 缩小像素，7×7 核 |

## 判定优先级

冻结 YOLO 已识别的 ID0 直接保留。几何质量充分且尺寸明确超出冻结区间时，v2 可将原目标重判为 ID0。尺寸临界、投影证据不足或几何归属冲突进入 REVIEW，重叠时会撤销不可信的尺寸重判。最终已确认 ID0、尺寸失败或数量不符优先 FAIL。前景异常本身产生 REVIEW，仍可因同时存在的硬条件进入 FAIL。前景辅助不得改变对象类别、置信度、数量及工单。

## 与既有 E3 的区别

E3 针对未锁定的 ID1–3、ID5 预测实际 U-Net Mask。它通过 `LocalForeground` 把局部正前景并入全图差分 Mask，并使用 U-Net 外轮廓的凸包替换原几何支持。全局背景及剩余残差判断仍运行。E3 在历史 Val80 让含残差的图从 42 张减到 29 张，但尺寸不确定性和硬失败原因仍在，80 张判定与 E0 一致。

本轮 F2 只处理与原 REVIEW 关联的已检测垫片。它使用观测到的残差与严守框归属的金属 Mask 的交集，保留内孔和邻件，追加对原残差分量的保护，避免分割后低于面积阈值时丢失剩余前景。F3 在相同限制上要求 C5 的内外径测量支持冻结原区间，只复核同一垫片的不确定性。两路都保持原全图检查及其他部件证据。

[P07 注册桥](../../../../src/p07_bridge.py) · [v2 形状守恒](../../../../src/models/baseline3/size_repaired.py) · [光照拟合与最终裁决](../../../../src/models/baseline3/size_candidate.py) · [P06 关联](../../../../src/p06_foreground.py) · [冻结配置](../../../../models/release/baseline3/size.json) · [E3 实现](../../../../src/improvements/unet_system_ablation.py) · [历史消融](../system_ablation_report.md)
