# 实时延迟运行记录

运行状态：COMPLETED_WITH_ERRORS；Camera 0；模式：computational。
computational仅测量当前输入的计算工作量，不能用于物理尺寸或规格验收，也不能视为已标定完整系统的等价性能。
三个模型共用持续打开的采集实例。初始化有效帧探测、跳过黑帧及预热均不计入正式延迟统计。
处理计时边界保持原样：新帧选定、预同步后开始，至推理/后处理/业务判定/校验及GPU完成同步结束。
显示开启时，Live计时从available_at至P07渲染、imshow及waitKey返回；不包含此前曝光/传输或物理屏幕刷新。
NumPy median；P95 method=linear；标准差ddof=0。观测Processing FPS按实际时间跨度计算，理论倒数容量单列。
实际读取分辨率、采集FPS与设备见capture_events.csv及run_config.json；不是代码请求值或录像FPS。
初始化仅排除近纯黑输入，不证明工位、曝光、内容、标定或物理尺寸验收有效。持续黑屏超时、正常采样阶段黑屏均明确失败。
完整逐帧数据、统计指标及错误分别见frame_latency.csv、summary.csv、run_config.json。
本记录不含正式测试集评价；软件fixture不属于实机性能证据。

| 模型 | 成功帧 | 初始化跳过黑帧 | Median ms | P95 ms | Live Median ms | Live P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline1 | 100 | 1 | 4.418 | 5.431 | 15.775 | 18.507 |
| baseline2 | 100 | 0 | 25.182 | 29.361 | 37.430 | 42.054 |
| baseline3 | 100 | 0 | 65.518 | 78.485 | 77.887 | 91.245 |

错误：['Baseline3: no geometry attempts in measurement frames; full-size branch performance NOT_VERIFIED']
