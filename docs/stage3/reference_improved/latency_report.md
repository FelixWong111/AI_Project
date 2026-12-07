# 离线运行代价

Intel Core i7-14650HX，16 核 24 线程，约 15.7 GiB 可见 RAM。GPU 为 RTX 4060 Laptop GPU，约 8 GiB 显存。Python 3.11.14、PyTorch 2.7.1+cu126，两张 Train 图用于同机预热。五方案探索和正式两方案分别独立运行。正式两方案复用同一张已解码 BGR 帧及唯一一次同步 YOLO，按实际共享阶段和独立增量重建各自处理延迟。计算覆盖预处理、模型、尺寸及前景检查与终判，排除图片解码、磁盘、资源采样、重复的缓存一致性核对及摄像头与 GUI。P95 使用 NumPy 线性百分位。

| 方案 | 帧数 | Median ms | P95 ms |
| --- | ---: | ---: | ---: |
| Reference | 90 | 281.42 | 370.06 |
| Improved | 90 | 284.38 | 390.18 |

正式共享运行进程每帧 CPU 时间中位数 281.25 ms、最大 578.13 ms，按总墙钟时间折算约 98.4% 的一个逻辑核。进程 RSS 中位数约 1,543 MiB，最大约 1,549 MiB。PyTorch 设备张量峰值约 80.6 MiB，缓存分配器最大保留约 94 MiB。`nvidia-smi` 90 次全设备采样，GPU 利用率中位数 3%、最大 35%，设备显存中位数 1,511 MiB、最大 1,520 MiB。全设备数字含驱动及同机其他应用。CPU、RSS 和 GPU 采样覆盖双方案共享进程，无法归属于单方案独占资源。

[时序与进程资源原记录](stage3_inference_trace.jsonl) · [全设备采样](gpu_telemetry.csv) · [分组延迟](condition_comparison.csv)
