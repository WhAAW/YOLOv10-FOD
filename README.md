# YOLOv10-FOD：面向足球比赛场景小目标检测的改进 YOLOv10

针对足球比赛场景中足球目标尺寸小、运动速度快及遮挡频繁等问题，本文提出改进的 YOLOv10 目标检测模型 YOLOv10-FOD。模型以 YOLOv10n 为基线，从**特征下采样、特征表达与边界框回归**三个环节进行改进，在公开的 Football Player Detection 数据集上提升足球小目标的检测精度，同时保持实时推理能力。

## 目录

- [1. 项目简介](#1-项目简介)
- [2. 方法概览](#2-方法概览)
- [3. 数据集](#3-数据集)
- [4. 实验结果](#4-实验结果)
- [5. 环境配置](#5-环境配置)
- [6. 仓库结构](#6-仓库结构)
- [7. 快速开始](#7-快速开始)
- [8. 训练与评估](#8-训练与评估)
- [9. 复现实验与消融](#9-复现实验与消融)
- [10. 注意事项与局限](#10-注意事项与局限)
- [11. 引用与许可](#11-引用与许可)

---

## 1. 项目简介

足球比赛视频的自动分析依赖对球员与足球的准确检测。与通用目标检测相比，该场景存在四个突出难点：

1. **目标极小**：足球在 1280×1280 输入中通常仅占数十像素，深层特征图上响应微弱；
2. **运动模糊与尺度突变**：球员快速跑动、摄像机推拉变焦导致外观退化；
3. **高频背景干扰**：观众席、广告牌与场地标线构成大量与足球相似的高频纹理；
4. **类别极度不平衡**：球员与足球实例比约 19.8∶1，模型容易偏向球员类别。

本项目在 YOLOv10n 上引入三个模块，分别对应上述难点：

| 模块 | 位置 | 作用 |
|------|------|------|
| **SPDConv** | 主干 P2–P4 下采样 | 以空间到深度重排替代步幅卷积，压缩分辨率时不丢失细粒度信息 |
| **EEFBlock** | 主干 P4/P5、颈部 P3/P4 | 在 PConv 轻量化结构上加入局部细节分支、固定边缘响应分支与 ECA 通道重标定 |
| **EAF-IoU** | 边界框回归损失 | 样本级指数注意力调制，无需批量统计，将梯度集中于中等定位质量样本 |

主要结果（单次实验，测试集 520 张图像）：

- 整体 mAP@0.5：**0.748 → 0.795**（+6.3%）
- 足球类别 mAP@0.5：**0.554 → 0.644**（+16.2%）
- 参数量：**2.7 M → 2.553 M**
- 端到端帧率：**72.7 FPS**（RTX 3060 Laptop GPU，约为 30 FPS 实时标准的 2.42 倍）

## 2. 方法概览

整体架构保持 YOLOv10 的主干—颈部—检测头结构不变，仅替换下采样与特征增强模块，因此可直接复用 YOLOv10 的免 NMS 端到端推理流程。详细推导与公式见仓库内 `paper.pdf`。

- **SPDConv**：输入 `C×H×W` 经 2×2 空间到深度重排得到 `4C×H/2×W/2`，再由 1×1 卷积压缩至 `C/2`，最后接 3×3 深度卷积。重排本身无乘加运算，参数主要来自通道压缩卷积。
- **EEFBlock**：`1×1 映射 → PConv (n_div=4) → 双分支（可学习 3×3 深度卷积 + 固定 Sobel/Laplacian 边缘卷积）→ 逐元素相加 → ECA → 1×1 映射 → 残差`。
- **EAF-IoU**：`L_EAF = (1 − IoU·e^{1−IoU})^{1.2}`，按任务对齐权重归一化后与 DFL 联合：`L_box = 7.5·L_EAF + 1.5·L_DFL`，DFL 离散区间数为 16。

## 3. 数据集

实验采用 Kaggle / Roboflow Universe 公开的 **Football Player Detection** 数据集（Roboflow v8 导出，CC BY 4.0 许可），包含 `player` 与 `football` 两类目标，标注格式为 YOLOv8。图像统一为 1280×1280 正方形，发布方已做离线增强（水平翻转 50%、随机裁剪 0%–25%、随机旋转 ±6°、亮度与曝光 ±20%、高斯模糊 0–0.75 像素）。

| 子集 | 足球 | 球员 | 总计 | 足球占比 | 球员占比 |
|------|-----:|-----:|-----:|--------:|--------:|
| train | 2,325 | 46,485 | 48,810 | 4.76% | 95.24% |
| valid | 275 | 5,132 | 5,407 | 5.09% | 94.91% |
| test | 145 | 2,758 | 2,903 | 4.99% | 95.01% |
| **总计** | **2,745** | **54,375** | **57,120** | **4.81%** | **95.19%** |

目录组织（YOLO 格式）：

```
data/football/
├── images/
│   ├── train/  ├── val/  └── test/
└── labels/
    ├── train/  ├── val/  └── test/
```

`data/football.yaml` 示例（类别顺序以数据集原始 `data.yaml` 为准）：

```yaml
path: ./data/football
train: images/train
val: images/val
test: images/test
nc: 2
names: ["player", "football"]
```

> 数据集不随仓库分发，请自行从 Kaggle / Roboflow Universe 下载并按上述结构放置。

## 4. 实验结果

### 4.1 与基线及轻量模型对比（测试集，单次实验）

| 模型 | P | R | mAP@0.5 | 参数/M | GFLOPs | football mAP@0.5 |
|------|---:|---:|--------:|-------:|-------:|-----------------:|
| YOLOv10n | 0.778 | 0.704 | 0.748 | 2.7 | 8.4 | 0.554 |
| YOLOv8n | 0.925 | 0.705 | 0.789 | 3.011 | 8.2 | 0.631 |
| YOLO11n | 0.889 | 0.695 | 0.761 | 2.590 | 6.4 | 0.576 |
| **YOLOv10-FOD (Ours)** | **0.845** | **0.716** | **0.795** | **2.553** | 9.7 | **0.644** |

### 4.2 推理效率（批大小 1，FP32，RTX 3060 Laptop）

| 模型 | 参数/M | GFLOPs | 推理/ms | 后处理/ms | FPS |
|------|-------:|-------:|--------:|----------:|----:|
| YOLOv10n | 2.708 | 8.4 | 8.49 | 0.53 | 84.1 |
| YOLOv8n | 3.011 | 8.2 | 7.87 | 6.80 | 56.8 |
| YOLO11n | 2.590 | 6.4 | 8.96 | 6.65 | 54.1 |
| **YOLOv10-FOD** | **2.553** | 9.7 | 10.27 | 0.55 | **72.7** |

### 4.3 消融实验

| 模型配置 | P | R | mAP@0.5 | football mAP@0.5 | 参数/M | GFLOPs |
|----------|---:|---:|--------:|-----------------:|-------:|-------:|
| YOLOv10n（基线） | 0.778 | 0.704 | 0.748 | 0.554 | 2.7 | 8.4 |
| + SPDConv | 0.898 | 0.682 | 0.775 | 0.604 | 3.69 | 10.7 |
| + EEFBlock | 0.872 | 0.676 | 0.762 | 0.580 | 2.262 | 7.6 |
| + EAF-IoU | 0.867 | 0.708 | 0.785 | 0.627 | 2.769 | 8.8 |
| + 三者联合 | 0.845 | 0.716 | **0.795** | **0.644** | **2.553** | 9.7 |

要点：三个模块分别贡献 0.027、0.014、0.037 的整体 mAP@0.5 增益，联合增益（0.047）低于简单相加（0.078），说明模块间存在重叠与竞争；EAF-IoU 的单模块增益最大，且与任一特征模块组合时均保持增益。

## 5. 环境配置

论文实验环境：

| 项目 | 配置 |
|------|------|
| 操作系统 | 64 位 Windows 10 |
| Python | 3.10.5 |
| 框架 | PyTorch（CUDA 12.8） |
| CPU | Intel Core i7-11800H |
| 内存 | 16 GB |
| GPU | NVIDIA GeForce RTX 3060 Laptop（6 GB） |
| 训练精度 | 混合精度（AMP） |

`requirements.txt`：

```text
torch>=2.4.0
torchvision>=0.19.0
ultralytics>=8.2.0
opencv-python>=4.8.0
numpy>=1.24.0
pyyaml>=6.0
matplotlib>=3.7.0
thop>=0.1.1
```

安装：

```bash
conda create -n fod python=3.10 -y
conda activate fod
pip install -r requirements.txt
```

> 如显存不足，可将训练批大小从 8 降至 4，或使用 `--imgsz 512`。

## 6. 仓库结构

```text
YOLOv10-FOD/
├── README.md
├── requirements.txt
├── paper.pdf                  
├── src/
│   ├── configs/
│   │   ├── yolov10n.yaml          # 基线配置
│   │   └── yolov10n-fod.yaml      # 改进模型配置
│   ├── models/
│   │   ├── spdconv.py             # SPDConv 实现
│   │   ├── eefblock.py            # EEFBlock（PConv + 双分支 + ECA）
│   │   └── eaf_iou.py             # EAF-IoU 与 DFL 联合损失
│   ├── train.py
│   ├── val.py
│   └── predict.py
├── data/
│   └── football.yaml
├── weights/
│   └── yolov10n-fod.pt            # 训练好的权重（可选，需自行训练）
└── results/
    ├── tables/                    # 对比、效率、消融结果（csv/md）
    └── figures/                   # 架构图、热力图、训练曲线
```

## 7. 快速开始

```bash
git clone <本仓库地址>
cd YOLOv10-FOD
pip install -r requirements.txt
# 将数据集放到 data/football/，并检查 data/football.yaml
```

单张图像或视频推理：

```bash
python src/predict.py --weights weights/yolov10n-fod.pt --source assets/demo.mp4 --conf 0.25 --imgsz 640
```

输出保存在 `runs/predict/`。

## 8. 训练与评估

所有模型均由官方配置构建并**从头训练**，不加载预训练权重；固定 60 轮、不启用早停，批大小 8，初始学习率 0.001，输入 640×640，混合精度；其余超参沿用 YOLOv10 官方默认值。

训练改进模型：

```bash
python src/train.py --cfg src/configs/yolov10n-fod.yaml --data data/football.yaml --epochs 60 --batch 8 --imgsz 640 --lr0 0.001 --amp --device 0
```

训练基线（用于对比）：

```bash
python src/train.py --cfg src/configs/yolov10n.yaml --data data/football.yaml --epochs 60 --batch 8 --imgsz 640 --lr0 0.001 --amp --device 0
```

在测试集上评估：

```bash
python src/val.py --weights weights/yolov10n-fod.pt --data data/football.yaml --split test --imgsz 640 --batch 1
```

评估指标为精确率（P）、召回率（R）与 mAP@0.5（置信度阈值 0.001、IoU 0.5，不使用测试时增强）。

## 9. 复现实验与消融

消融通过开关控制，对应论文表 5：

```bash
# 仅 SPDConv
python src/train.py --cfg src/configs/yolov10n-fod.yaml --use-spd --no-eef --loss ciou --data data/football.yaml --epochs 60 --batch 8 --imgsz 640

# 仅 EEFBlock
python src/train.py --cfg src/configs/yolov10n-fod.yaml --no-spd --use-eef --loss ciou --data data/football.yaml --epochs 60 --batch 8 --imgsz 640

# 仅 EAF-IoU
python src/train.py --cfg src/configs/yolov10n-fod.yaml --no-spd --no-eef --loss eaf --data data/football.yaml --epochs 60 --batch 8 --imgsz 640

# 三者联合（完整模型）
python src/train.py --cfg src/configs/yolov10n-fod.yaml --use-spd --use-eef --loss eaf --data data/football.yaml --epochs 60 --batch 8 --imgsz 640
```

预期结果见 [4.3 消融实验](#43-消融实验)。由于测试集仅 520 张图像、足球实例 145 个，绝对数值会随随机种子与硬件略有波动。

## 10. 注意事项与局限

- 数据集类别极度不平衡（19.8∶1），评估时应同时报告 `football` 类别指标。
- 本文仅使用单帧图像，未引入时序关联，无法直接完成跟踪与身份关联；快速运动与长时遮挡场景仍不及检测+跟踪方案。
- 实验基于单一公开数据集与单一 GPU 平台，绝对帧率随硬件与部署框架变化，跨平台比较应看相对趋势。
- 训练集图像多来自固定机位转播，真实比赛的摇摄、俯拍与夜间灯光可能影响泛化，结论应理解为该协议下的相对改进。
- 未报告 mAP@0.5:0.95 与 AP_S；足球标注框小、边界主观性强，高 IoU 阈值下指标对标注噪声更敏感。

## 11. 引用与许可

如使用本仓库或论文中的方法，请引用仓库内 `paper.pdf` 所载论文：

> YOLOv10-FOD：面向足球比赛场景小目标检测的改进 YOLOv10 模型。

- 数据集：Football Player Detection（Roboflow v8 导出），遵循 **CC BY 4.0**。
- 代码：遵循仓库根目录 `LICENSE` 文件的许可条款。
- 本工作建立在 [YOLOv10](https://github.com/THU-MIG/yolov10)、[FasterNet](https://github.com/JierunChen/FasterNet)、[SPD-Conv](https://github.com/labsik/SPD-Conv) 等开源工作之上，遵循其原始许可。
