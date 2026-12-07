# 关闭与删除

日常 app.py、predict.py 和 P08 标准入口默认使用正式冻结注册表。实验入口选 `--modes reference` 时不为实例绑定候选，配置文件也默认为关闭。

如决定不保留，将 change_manifest.json 中列出的新增候选源码、配置、专用脚本、专用测试及文档移出仓库。实验记录可独立归档，专属目录为 results/stage3/washer_verification/。现有冻结权重、配置、判定模块及用户原有工作区改动无需回退。

验证方式为在删除候选后运行 `python scripts/verify_models.py --load-models`，再按正式入口执行一个有固定工单的公开样本，与参考 `images.csv`、`objects.csv`、`counts.csv` 比较。本轮开关关闭时整个 Val80 与历史冻结文件逐行一致；阻止导入候选后，真实正式推理 A005 的状态、对象和计数也完全一致。

如只移除本项，逐一按清单操作。父目录可能包含其他成员的工作，直接保留。
