# Stage 3 S2 螺钉原图边缘精修

## 证据与范围

沿用冻结 Baseline3 v2、YOLO、U-Net C seed 123、dataset_v002 与 split_v002。正式标定、尺寸带、工单、ID0 拒识和冻结前景保持原样。Val80 用作既有开发验证集。Stage 3 Reserved90 保持封存。

先复核前轮 E1 的 12 张退化图，其中 5 张因头下长度产生 False FAIL，1 张因螺纹外径产生 False FAIL，6 张由 PASS 变为 REVIEW。加上来自 U-Net 内部 Val 的 E03/g5，共保留 13 张图和 16 个目标的原始图像路径、SHA256、原图 ROI、YOLO 框、两个 U-Net Mask、测量叠加及坐标与截面数据。部分目标缺少人工轮廓，记录为 `NO_PAIRED_MANUAL_POLYGON`。现有人工轮廓均来自已验证的 P03 Polygon。 [前轮系统消融](../system_ablation_report.md) · [原始退化案例复核](../../../../outputs/stage3/unet/s2_screw_refinement/audit-20261206T035607Z-f5b90b33/cases.json)

人工参照用于解释像素几何偏差。已知实物卡尺参考和相同成像状态下的量测误差界均缺失。尺寸模块保存的毫米值是按冻结标定换算的投影候选，真实物理尺寸的 MAE 状态为 `NOT_AVAILABLE`。

## 方法与质量检查

S2 从 U-Net 螺杆 Mask 估计测量轴、起止位置和每一截面的候选范围。全部搜索均在原始分辨率灰度 ROI 上进行。头杆交界在杆两侧的头部翼区寻找从金属到背景的亮度阶跃。两侧都要有多条扫描线在接近的位置找到同一跃迁，形成头部宽侧翼消失的证据。螺杆末端采用穿过杆体中部的多条轴向扫描线，用边缘极性、沿截面的相邻位置一致性及外侧背景检查末端。

螺纹横截面在轴向中段排布。左右同时需要边缘极性、梯度、外侧背景和内侧金属反差的支持。限制脱离 Mask 的向外搜索范围，防止在连续阴影或邻件边缘上取到更宽尺寸。保留跨三个轴向区间的重复测量，使用 P85 代表高分位牙顶包络，记录各区间相对 Mask 的偏移与所有受支持截面。梯度峰采用局部二次拟合获取亚像素位置。重复性、Mask 偏离、冻结几何分歧以及起止多解都会进入质量检查。

S0 使用冻结几何。S1 复现 E1 直接 Mask 尺寸和 E1 原有回退。S2 只尝试螺钉尺寸精修。原图证据不充分时送出 `UNMEASURABLE`，冻结裁决据此进入 REVIEW，已成立的 ID0 和数量不符仍优先 FAIL。垫圈、螺母和全图前景保持 S0，S2 出现较大方法分歧时也进入 REVIEW。该策略可通过独立配置的 `enabled` 关闭。

在 dataset_v002 Train 中用 30 个带人工 Polygon 的螺钉先验证，三类各 10 个，采用人工框引导开发。初步版本对部分外缘产生宽度高偏，随后收紧外侧搜索和背景证据并采用 P85，确定最终配置。最终通过质量检查的 22 个同实例上，杆长 MAE 从 13.17 降至 8.63 px，螺纹外径从 5.70 变为 5.98 px。8 个 S2 拒绝量测仍保留在记录。配置冻结后执行一次 Val80 三路正式对照。 [开发记录](../../../../outputs/stage3/unet/s2_screw_refinement/development-20261206T035810Z-ecb56bfd/development.json)

## Val80 整图判定

**S2 优于 S1 的整图准确率和误拒表现，但仍低于 S0。正式 Baseline3 保留 S0。** 三路共用每图一次真实 YOLO，原始检测与前轮快照完全一致，且 S0、S1 的逐图、目标、计数三表分别与历史 E0、E1 逐行相等。

| 指标 | S0 冻结 v2 | S1 直接用 Mask | S2 原图精修 |
| --- | ---: | ---: | ---: |
| 全输入准确率 | **78.75%（63/80）** | 67.50%（54/80） | 68.75%（55/80） |
| FAIL Precision / Recall / F1 | 95.24% / 100% / 97.56% | 83.33% / 100% / 90.91% | 88.89% / 100% / 94.12% |
| False PASS | 0 | 0 | 0 |
| False FAIL | **2** | 8 | 5 |
| REVIEW | **15** | 18 | 20 |
| 真实 PASS 放行 | **23/40** | 14/40 | 15/40 |
| 已判定覆盖率 | **81.25%** | 77.50% | 75.00% |
| 已判定准确率 | **96.92%** | 87.10% | 91.67% |
| ID0 TP / FP / FN | 25 / 5 / 0 | 25 / 14 / 0 | 25 / 8 / 0 |
| ID0 Precision / Recall | 83.33% / 100% | 64.10% / 100% | 75.76% / 100% |
| 螺钉量测质量通过率 | 213/227（93.83%） | 222/227（97.80%） | 177/227（77.97%） |

量测通过率以去除冻结 ID0 后的 227 个螺钉为分母。S1 的 222 次包含 221 次直接尺寸通过和 1 次由冻结算法补足。S2 有 50 次未确认量测。18 次缺乏双侧截面，18 次头杆交界不充分或存在多解，5 次不满足末端证据，6 次 Mask 种子未通过，3 次与原几何测量明显冲突。合成测试证实末端落在搜索窗内侧边缘时，窗口可能缺少足够的杆体上下文，此时会进入 REVIEW。 [完整指标及证据](../../../../outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/summary.json)

### 12 张历史退化样本

| 图片 | S0 | S1 | S2 | 主要原因与结果 |
| --- | --- | --- | --- | --- |
| A048 | PASS | FAIL | REVIEW | ID1 头下从 954.87 px 修到 914.93 px，撤销其尺寸拒识。ID2 两种量测分歧仍触发 REVIEW。 |
| A195 | PASS | FAIL | FAIL | 头部几乎被全部纳入杆 Mask，杆长从 1,028.97 px 降到 947.73 px，仍超经验上限。 |
| A197 | PASS | FAIL | FAIL | 头下从 1,031.62 px 降到 948.57 px，仍超经验上限。 |
| A207 | REVIEW | FAIL | REVIEW | 撤销杆长误拒，冻结垫圈椭圆和前景障碍仍在。 |
| A208 | REVIEW | FAIL | REVIEW | 头杆交界缺少可靠边缘，原垫圈量测和残差未解决。 |
| H040 | REVIEW | FAIL | REVIEW | 外径由 158.34 px 改为 162.80 px，回到临界状态。原螺母对边仍临界。 |
| A095 | PASS | REVIEW | PASS | 头下从 373.99 px 修到 356.55 px，恢复放行。 |
| A100 | PASS | REVIEW | PASS | 头下从 369.96 px 修到 357.31 px，恢复放行。 |
| A114 | PASS | REVIEW | REVIEW | 双侧螺纹边缘支持不足。 |
| A115 | PASS | REVIEW | REVIEW | 头杆交界支持不足。 |
| A116 | PASS | REVIEW | REVIEW | 双侧螺纹边缘支持不足。 |
| A133 | PASS | REVIEW | PASS | 头下从 366.64 px 修到 348.10 px，恢复放行。 |

6 次 S1 新增误拒中，4 次退出 FAIL，且都转入 REVIEW。另有 H059 从 REVIEW 变为新 False FAIL。该图 ID2 的头下长度由冻结 v2 的 270.00 px 改为 257.99 px，换算的投影长度 7.215 mm 及局部区间低于冻结经验下界 7.312 mm。A058 与 H043 从正确 PASS 变为 REVIEW。S2 最终少 3 次 False FAIL，并净增 1 张正确放行。所有原正确 FAIL 均保留。 [80 张状态与原因](../../../../outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/paired_decisions.csv) · [重点退化图和精修叠加](../../../../outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/refined_diagnostics)

## 同一图像的像素尺寸对照

Val80 仅有 9 个参与计分的目录内螺钉带已配对人工 Polygon。S0、S1、S2 可测数分别为 6、9、4，三路共同可测 4 个。下表只比较这 4 个。全体可测子集的值另存在结构化汇总，样本量不同。

| 相对人工 Polygon 的原图误差 | S0 | S1 | S2 |
| --- | ---: | ---: | ---: |
| 头下长度 MAE | **5.23 px** | 9.03 px | 6.51 px |
| 头杆交界轴向 MAE | 4.16 px | 9.34 px | **3.35 px** |
| 末端轴向 MAE | 3.86 px | **2.55 px** | 6.54 px |
| 螺纹外径 MAE | **3.13 px** | 3.30 px | 3.69 px |

S2 改进了这 4 个同目标上的头杆交界和相对 S1 的杆长。末端和外径总体精度未改善。A048 的长螺钉提供了可见的头部误分及修复证据，头杆起点轴向误差从 28.18 px 降到 2.61 px。A195 和 A197 缺少独立人工 Polygon，图像能说明 S2 削减了头部多分，剩余长度差仍需以实物与参考起止口径核对。 [A048 对齐图](../../../../outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/refined_diagnostics/A048_det0/measurement_overlay.png) · [像素误差表](../../../../outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/manual_pixel_errors.csv) · [端点误差分析](../../../../outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/endpoint_analysis.json)

### E03/g5

原 Mask 将头杆交界、末端和两侧边界一并向外扩张，截面宽度分布仍然稳定。此次边缘分析的 32 个支持截面分布在三个轴向区间，估计牙顶 P85 为 136.47 px，低于直接 Mask 外径 142.89 px，仍高于同口径人工栅格参考 126.71 px。单独评估末端搜索时，轴向外偏从 14.47 px 降为 6.93 px。头杆交界出现两个相近强度、位置不同的跃迁候选，S2 标记为 `SHOULDER_EDGE_TRANSITION_AMBIGUOUS`，整组尺寸无有效输出。该图保持原检测 ID0 拒识。 [E03/g5 原图与测量证据](../../../../outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/refined_diagnostics/E03_det0)

## 延迟与集成判断

| 同次运行 Median / P95 | S0 | S1 | S2 |
| --- | ---: | ---: | ---: |
| 完整离线处理 | 480.3 / 1,145.0 ms | 703.1 / 1,441.5 ms | 889.1 / 2,106.6 ms |
| 尺寸验证处理 | 258.9 / 658.7 ms | 299.4 / 756.5 ms | 458.1 / 1,465.4 ms |
| 冻结链路之后的增量处理 | — | 167.5 / 336.9 ms | 269.2 / 1,022.1 ms |

共用同次真实 YOLO 和冻结 v2 的实测成本，各候选计入各自 CUDA 同步及尺寸处理，排除 3 张预热图、解码和结果写出。S2 完整处理中位数较 S1 增加约 186 ms，较 S0 增加约 409 ms。P95 较 S1 增加约 665 ms。此处为离线图像实验，摄像头和 GUI 时延未测。

**S2 暂不进入 Hybrid 系统候选。** 保留头杆交界的边缘共识作为后续研究模块。当前末端位置、双侧边缘覆盖及方法冲突导致更多 REVIEW，且 H059 出现新的误拒。下一轮若做 Hybrid，应先用已知实物尺寸验证端点定义和拒识证据，再单独验证仅在原算法无法量测时调用 S2 的策略。冻结规格带继续保持原值。

## 验收、文件和复现

项目 343 项测试通过，含 6 项 S2 专项测试。首次合成测试暴露末端搜索上下文限制，随后保留该边界的拒测测试，并用搜索窗内具备上下文的图验证可恢复端点。Val80 数据和配置在验收期间没有改动。权重、标定、冻结划分、原 E0/E1 预测和正式 Baseline3 均保持原样。 [运行协议和哈希](../../../../outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/protocol.json) · [最终测试日志](../../../../outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/software_tests_final.log)

独立实现位于 [S2 实验目录](../../../../scripts/stage3/unet/s2_screw_refinement/)，由 [S2 参数](../../../../config/improvements/s2_screw_refinement.json) 控制。验证命令从项目根目录执行，每次生成新目录。

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path outputs).Path
$env:PYTHONUTF8 = '1'
.venv311/Scripts/python.exe -B -u scripts/stage3/unet/s2_screw_refinement/study.py audit
.venv311/Scripts/python.exe -B -u scripts/stage3/unet/s2_screw_refinement/study.py development
.venv311/Scripts/python.exe -B -u scripts/stage3/unet/s2_screw_refinement/study.py validation
.venv311/Scripts/python.exe -B -u scripts/stage3/unet/s2_screw_refinement/study.py diagnostic --run-dir <run_dir>
```
