# Stage 2实机计时

## 独立计算性能模式

默认`--mode formal`保留原行为，标定分辨率不匹配仍报错。显式使用以下命令才能测量当前Camo像素输入的计算路径：

```powershell
python scripts/benchmark_live.py --mode computational --camera 0 --warmup 20 --frames 100 --models baseline1 baseline2 baseline3 --init-timeout 30 --ready-frames 3
```

独立结果目录为`results/live_benchmark_computational/<run_id>/`。Baseline1/2执行原推理；仅Baseline3使用脚本内的ComputationalBackend，不修改正式backend、注册表、标定、权重或参数。先调用正式infer一次（包含YOLO、原标定保护及计数处理）；若标定不匹配，则从同一帧的原始像素和YOLO框裁取与v2相同的ROI、排除邻件，调用原measure_object、assess及foreground_conservation。不会再次运行YOLO，也不使用缓存测量。

旧px/mm仅作为原数学计算所需的未验证数值输入，不修改它，也不宣称适用于当前Camo。数值规格比较会计算但其结论被丢弃；不据此改类或生成有效规格判定。诊断最终为REVIEW，标签及图像分数为空，physical_dimensions_valid/specification_decision_valid为false。它不属于模型分类评价，也不替代物理标定验收。

计时中的infer包含正式路径调用、深拷贝、上述附加ROI/几何/数值比较/前景步骤及诊断结果构造；处理同步、显示计时、预热和统计边界不变。它测的是当前1280×720数据上的实际执行路径，不是未来正确标定系统的等价耗时。原分辨率、每帧measurement尝试/完成数量、geometry_status_counts及标定状态均记录；几何方法可能因实际输入质量提前返回不可测，应按真实记录解释耗时。无任何目录目标可测导致正式采样全程无几何调用时，仍标记工作量未验证，不能伪造ROI来补足。

同名report.md仅生成中文运行记录。两种模式均使用新目录，不覆盖既有正式或失败记录。

运行`python scripts/benchmark_live.py`，复用正式注册表、FrameProvider、真实Adapter和P07渲染。默认Camera0，逐模型20个新帧预热、100个新帧测量，batch1，不测Final。先关app.py并在Camo Studio确认手机输出真实白色哑光工位。

默认启用显示。主Live边界为`FrameProvider.available_at`至处理、结果校验、GPU同步、P07渲染、`imshow/waitKey`返回，含帧可用后的排队，不含此前曝光、Camo传输或物理屏幕刷新。纯processing时间另记：预同步结束后进入infer至结果校验及完成同步；加载、预热、哈希、日志、导出不进入processing边界。

Baseline3必须是正式size_repair_v2，不能用YOLO-only。实际尺寸次数和标定兼容性单列；当前1280×720 Camo不在3024×4032照片标定范围，拒绝测量路径的耗时不能冒充完整实物尺寸验收。先补Camo标定，不能关闭核验。

三个模型共用一个持续打开的FrameProvider，模型切换不主动关闭/重开Camo，结束或异常退出时统一释放。底层驱动读失败仍会按既有FrameProvider逻辑重连，所有失败读保留。

每个模型预热前，以`--init-timeout 30`秒为总上限等待`--ready-frames 3`个连续、非近纯黑的新read。沿用原有近纯黑判据（所有像素值≤1），仅用于采集初始化，不能证明场景有效。初始化帧全部不参与推理、预热或正式计时；跳过黑帧记入frame_latency.csv的initialize/SKIPPED_BLACK、summary.csv的initialization_skipped_black_frames及run_config.json的initialization。持续黑屏或无有效流则限时失败，记录INITIALIZATION_TIMEOUT；正常预热/测量阶段遇到黑帧仍明确报错，不静默丢弃困难样本。

每次采样必须有新read ID且available_at晚于上一轮完成，不复用初始化帧或缓存。FAIL/REVIEW正常计时，ERROR、断连、超时单列。至少20成功新帧，不足则标不足。相同像素不能证明不同物理内容。

每run独立保存frame_latency.csv、capture_events.csv、summary.csv、run_config.json、中文report.md，不覆盖旧run，不生成英文报告。NumPy median/linear P95，ddof0标准差；记录硬件/软件/设备/权重SHA和大小、实际分辨率、RSS/CUDA内存。capture_events.csv记录实际读取分辨率和采集线程FPS，selection_kind区分initialize/sample；run_config.json按模型汇总actual_resolutions、actual_backends和capture_fps_observed（min/max/last/samples，包含初始化读，原始记录可按phase分开）。没有可靠分段钩子的预处理/纯模型/后处理时间为null，不估算。

Capture FPS来自采集线程；observed_processing_fps/observed_sample_fps按实际采样时间跨度计算。processing_fps采用观测吞吐，theoretical_serial_capacity_fps仅为1000/平均processing毫秒的理论容量，不能当持续FPS。

```powershell
python scripts/benchmark_live.py --camera 0 --frames 100 --warmup 20 --models baseline1 baseline2 baseline3 --init-timeout 30 --ready-frames 3
# 诊断用，不满足含显示的课程边界：
python scripts/benchmark_live.py --no-display
```

历史失败记录results/live_benchmark/20261126T084556Z-4c0c8255保留不变：Baseline1/3在warmup因黑帧退出；Baseline2完成100帧（该次warmup为10，详见原配置）。脚本原先逐模型重新打开Camo，可能放大启动黑帧问题；尚未用新的实机运行证明这是唯一原因。软件fixture不计入实机性能，后续真实运行必须满足工位、有效画面和Baseline3标定兼容要求。
