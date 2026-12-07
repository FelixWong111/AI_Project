# H018 邻件分离专项

冻结 YOLO 给出各自的 ID5 垫片、ID3 螺钉，两个原框 IoU 为 0.148。两个类别用各自的通道和 ROI 恢复到原图，仍有 **5,194 像素共同覆盖**。将掩模严格裁到各自检测框后，重叠仍是 **5,194 像素**。类别约束的诊断图只把可靠独占部分归入两类，全部冲突像素维持未分配。

原图边缘检测在重叠区域得到 **868** 个边缘像素。与彩色叠加一起检查时，可见螺纹和接触位置存在多条边，尚无经验证的连续物理分界可以把冲突像素分给两个零件。保持 H018 为 REVIEW。本轮没有强行切分或放宽内孔门槛，也没有把候选分界应用到其他图。

- [原始掩模](results/residual-20261206/H018/raw.jpg)
- [ROI 裁切](results/residual-20261206/H018/box_clipped.jpg)
- [类别独占与留空](results/residual-20261206/H018/class_exclusive_abstention.jpg)
- [局部观测边缘](results/residual-20261206/H018/observed_edges.jpg)
- [实际像素统计](results/residual-20261206/H018/ownership.json)
