# NOTICE

本仓库的 `ultralytics/` 目录来自 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（AGPL-3.0），并针对足球小目标检测任务进行了修改与扩展：

- `main.py` 为课程项目新增的训练/评估入口；
- 论文中的模型改进（SPDConv、EEFBlock、EAF-IoU）通过 Ultralytics 的自定义模块与模型 yaml 机制接入，相关配置位于 `ultralytics/cfg/models/v10/`。

Ultralytics 原始代码版权归 Ultralytics Inc. 所有，遵循 AGPL-3.0。本仓库整体亦以 AGPL-3.0 发布，许可证全文见 `LICENSE`。
