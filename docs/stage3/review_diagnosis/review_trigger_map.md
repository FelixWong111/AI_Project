# REVIEW触发链

|文件和函数|行|条件|阈值或依赖|
|---|---:|---|---|
|src/inference/batch.py main|约40|解码失败进入ERROR|BGR图像解码及校验，非REVIEW|
|src/models/baseline3/inference.py infer|86|单图YOLO返回原图框；原始检测状态为待工单复核|conf=.35，NMS=.50，原图坐标|
|src/models/baseline3/size_repaired.py process_observations|130–147|分辨率不匹配，尺寸无效|3024×4032，已有物理适用条件需单独验证|
|同文件 process_observations|148–165|ROI扩边、排除邻件后测量失败形成不可测证据|24px或框长边35%，原图像素|
|src/models/baseline3/geometry_repair.py target_contours/screw_exterior/measure_object|15–200|低对比、轮廓失效、轴/头杆/杆外缘失败等被捕获并转为UNMEASURABLE|冻结selection参数；至少8或20%外缘截面，带连续与宽度一致性|
|src/p06_geometry.py dimension/washer_geometry|27、464–522|旧px/mm转换；椭圆支持退化、内孔歧义、角覆盖不足使尺寸不可用|等比px/mm、最少轮廓点及角覆盖|
|src/models/baseline3/size_repaired.py assess|17–51|质量/关键量缺失、置信区间跨带、名义规格与经验带冲突|冻结经验带、provisional_allowance_mm、局部不确定性|
|同文件 process_observations|173–190|带外可转ID0；不可测/边界/冲突进入Review原因；前景未完整或对象重叠加入原因，重叠时撤回尺拒|前景G01、面积/照明/关联阈值；35%形状重叠检查|
|src/models/baseline3/size_candidate.py rejudge|193–209|检测上限加入Review；任一ID0、数量不符或确证规格拒识先判FAIL，否则有Review原因才REVIEW|max_det=300；工单；0类预期0|
|src/p07_ui.py InferenceWorker|约44–57|传递REVIEW并验证合同，异常映射ERROR|显示不重写模型决策|
|src/evaluator.py / p08_object_observations.py|image_level_details及对象配对|REVIEW保留，排除于二分类完成子集，保留于覆盖和全输入；对象另评|固定真值、同类IoU≥.50|

上游证据失败 → 对象尺寸结论 → 前景支持不足可能进一步传播 → FAIL优先的工单决策。直接触发日志及被FAIL覆盖的Review理由可分别查逐图输出。
