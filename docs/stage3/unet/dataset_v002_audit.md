# P03 最终回传与 dataset_v002 验收

本轮冻结 147 个可用目标。新分组保持上一轮内部 Val 的 4 个原场景。正式 Baseline3、原始回传、dataset_v001 和 Pilot 检查点保持原样。未训练模型，未访问 Stage 3 Reserved90。

## 版本与 Bounding Box

两份回传均有 21 份 JSON、164 条 Polygon，图片身份、尺寸、类别计数及对象数一致。按 Polygon 的标签、组号及有序坐标逐条比对，两份几何完全一致，8 份文件的 Polygon 顺序不同。17 条 Polygon 未填组号，其中涉及清单内 6 个螺钉实例。接收时按目标家族和原框空间唯一性核对，组号的补填只发生在工作记录。清单外的垫圈等新增轮廓不纳入本轮训练。

实测目录角色与口头说明相反。`P03_Batch123_最新标点_JSON_复核交付版_20261206` 保持已有原框。`P03_最终交付文件夹_20261206` 在 18 份文件中改变了 Rectangle，两版相差 42 个框的坐标。其中 37 个是既有框的修改，另 5 个是两版都新增、但坐标不同的人工框。未发现其中一版独有的增删对象。

逐框记录原始、保框和改框的坐标、差值、IoU、以可见 Polygon 为参照的越框距离及实际 18% padding 下的 ROI 覆盖。37 个既有框中，7 个改后减少轮廓越框，29 个无覆盖收益，1 个略降低覆盖。5 个新增框在两版都包住对应轮廓。42 个比较框都未因改框从完整 padded ROI 转为裁掉所关联轮廓。改框仍可能改变裁剪窗口、缩放与 letterbox，所以 U-Net 两种编码器应共享同一冻结 ROI 数据。所谓标定零件的框在 JSON 中是普通目标 Rectangle。本轮没有改动 mm/px、标尺标定、相机参数或尺寸核验。框的覆盖以返回轮廓和图像叠加为证据，物理真值仍需实测。

H085/g2 的原框下边约少 10.33 px；改框相对原框向右约 16.51 px、向下约 30.79 px，IoU 0.901。扩大后的紧框包住现有头部轮廓，作为后续修框依据合理。原框加现行 padding 已完整覆盖，dataset_v002 仍采用原框。H121/g2 的重描末端越原紧框约 12.33 px，原 padded ROI 仍覆盖。H097/g2、H100/g1、H138/g4 和 H139 部分目标也有紧框覆盖改善；不能据此批准全部修改。

[逐文件比较](../../../outputs/stage3/unet/final_intake_20261206/version_diff.csv) · [逐框坐标与 ROI](../../../outputs/stage3/unet/final_intake_20261206/rectangle_diff.csv) · [逐框叠加图](../../../outputs/stage3/unet/final_intake_20261206/box_comparisons/)

## 按实例验收与合并

已有普通框始终取最初包。Batch01/02 未指定重描的目标取历史 v1 的 Polygon。E22/g2、E40/g5、H121/g2 只替换对应两条新 Polygon，三个新螺杆轮廓均通过自交检验。H121/g2 保留原 Rectangle。IMG_3480 接受回传版小垫圈人工框和内外孔轮廓，均为组号 1，类别 `non_catalogue`。H085/g2 只核对覆盖，沿用原 Polygon 和原框。同图其他已完成历史标注不被整份回传覆盖。

11 项历史 `ACCEPTED_BOUNDARY_TOLERANCE` 的图片及原 Polygon 坐标哈希均匹配。其余目标结合原图复核头杆交界、邻件与共边差。本轮仅把无语义冲突且约 1%/8 px 以内的螺杆共边误差作为可接受候选，保留坐标。该分级用于本批数据验收。Batch03 接收 47/48；H100/g1 暂隔离，3274 个像素位于整钉外，占螺杆 1.808%，最远约 6.71 px，偏差沿杆缘出现。P03 应复核两条线的齿顶外包络，不需要改类别或原框。两份回传的 Polygon 一致，换另一份也不能消除此问题。

[逐目标验收](../../../outputs/stage3/unet/final_intake_20261206/instance_audit.csv) · [新增目标叠加图](../../../outputs/stage3/unet/final_intake_20261206/overlays/) · [H100/g1](../../../outputs/stage3/unet/final_intake_20261206/overlays/H100_g1.png)

## 版本规模与对照训练条件

148 个任务实例中接受 147 个，隔离 1 个。接受的 45 个垫圈中，27 合法、18 ID0。102 个螺钉中，ID1 为 28、ID2 为 28、ID3 为 30、ID0 为 16。比 v001 的 13 个有效螺钉增加 89 个。

| 分组 | 图片／场景 | 目标 | 垫圈 | 螺钉 |
| --- | ---: | ---: | ---: | ---: |
| Train | 55 | 127 | 39 | 88 |
| 内部 Val | 4 | 20 | 6 | 14 |
| 独立 Test | NOT_AVAILABLE | — | — | — |

59 个场景中有 6 件已编号实物，32 个实例可追溯到这些实物，115 个实物身份仍为 UNKNOWN。Train/Val 按场景、已知实物、像素哈希及感知哈希连接分组，未发现共享已知组或相同像素。Val 的 20 个实例全缺实物编号，结果只能作场景级开发评价。P02 仍需补实物映射，优先确认未知 ID0 和同规格独立实物。

现在可在同一 Train/Val、固定 ROI、相同训练预算下比较小型 U-Net 和预训练 Encoder U-Net。证据只支持内部分组对照。待独立实物和场景补齐后才能主张泛化。

[接受清单](../../../data/stage3/unet/dataset_v002/accepted/annotation_manifest.csv) · [冻结划分](../../../data/stage3/unet/dataset_v002/splits/split_v002/split_summary.json) · [完整验收记录](../../../data/stage3/unet/dataset_v002/dataset_receipt.json)
