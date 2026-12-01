# YOLOv10-FOD

面向足球比赛场景小目标检测的改进 YOLOv10 模型。以 YOLOv10n 为基线，从**特征下采样、特征表达与边界框回归**三个环节进行改造，在 Football Player Detection 数据集上提升足球小目标精度，同时保持实时推理能力。

## 方法概览

| 模块 | 位置 | 作用 |
|------|------|------|
| SPDConv | 主干 P2–P4 下采样 | 空间到深度重排替代步幅卷积，压缩分辨率时保留细粒度信息 |
| EEFBlock | 主干 P4/P5、颈部 P3/P4 | PConv 轻量化结构 + 局部细节分支 + 固定 Sobel/Laplacian 边缘分支 + ECA |
| EAF-IoU | 边界框回归 | 样本级指数注意力调制，按任务对齐权重归一化后与 DFL 联合 |

- SPDConv：`C×H×W → 4C×H/2×W/2 → 1×1 卷积压缩至 C/2 → 3×3 深度卷积`
- EEFBlock：`1×1 → PConv(n_div=4) → (DWConv3×3 + EdgeConv) → ECA → 1×1 → 残差`
- EAF-IoU：`L_EAF = (1 − IoU·e^{1−IoU})^{1.2}`，`L_box = 7.5·L_EAF + 1.5·L_DFL`（DFL 区间数 16）

### 模型结构

![图 1  YOLOv10-FOD 整体架构](./pic/fig1.png)

*图 1　YOLOv10-FOD 整体架构：P2–P4 下采样替换为 SPDConv，主干 P4/P5 与颈部 P3/P4 的 C2f 替换为 EEFBlock，其余结构保持 YOLOv10 原状。*


## 实验结果

测试集（520 张图像，单次实验）：

| 模型 | P | R | mAP@0.5 | 参数/M | GFLOPs | football mAP@0.5 |
|------|---:|---:|--------:|-------:|-------:|-----------------:|
| YOLOv10n | 0.778 | 0.704 | 0.748 | 2.7 | 8.4 | 0.554 |
| YOLOv8n | 0.925 | 0.705 | 0.789 | 3.011 | 8.2 | 0.631 |
| YOLO11n | 0.889 | 0.695 | 0.761 | 2.590 | 6.4 | 0.576 |
| **YOLOv10-FOD** | **0.845** | **0.716** | **0.795** | **2.553** | 9.7 | **0.644** |

推理效率（RTX 3060 Laptop，批大小 1，FP32）：**72.7 FPS**，后处理 0.55 ms（YOLOv10 免 NMS）。

消融（整体 mAP@0.5 / football mAP@0.5）：

| 配置 | 整体 | football | 参数/M | GFLOPs |
|------|-----:|---------:|-------:|-------:|
| 基线 | 0.748 | 0.554 | 2.7 | 8.4 |
| + SPDConv | 0.775 | 0.604 | 3.69 | 10.7 |
| + EEFBlock | 0.762 | 0.580 | 2.262 | 7.6 |
| + EAF-IoU | 0.785 | 0.627 | 2.769 | 8.8 |
| + 三者联合 | 0.795 | 0.644 | 2.553 | 9.7 |

### 特征响应可视化

![图 2  FasterBlock 与 EEFBlock 的特征热力图对比](pic/fig2.png)

*图 2　FasterBlock（中）与 EEFBlock（右）的特征热力图对比：EEFBlock 将观众席、广告牌等高频纹理抑制为低响应区域，目标响应更集中于真实标注框附近。*

## 环境

- 64 位 Windows 10，Python 3.10.5
- PyTorch（CUDA 12.8）
- NVIDIA GeForce RTX 3060 Laptop（6 GB），16 GB 内存
- 训练：640×640，batch 8，lr0 0.001，60 轮，不启用早停，混合精度

```bash
conda create -n fod python=3.10 -y
conda activate fod
pip install -r requirements.txt
```

## 仓库结构

```text
YOLOv10-FOD/
├── main.py              # 训练 / 验证命令行入口
├── requirements.txt
├── README.md
├── LICENSE              # AGPL-3.0（含 vendored Ultralytics）
├── NOTICE.md            # 第三方代码说明
└── ultralytics/         # Ultralytics 代码库（含自定义模块与模型配置时需要在此扩展）
    ├── cfg/models/v10/  # YOLOv10 模型 yaml
    ├── nn/modules/      # 网络模块实现
        ├── spdconv.py   # SPDConv 实现
        ├── eefblock.py  # EEFBlock（PConv + 双分支 + ECA）
        └── eaf_iou.py   # EAF-IoU 与 DFL 联合损失  
```

## 使用

数据集按 YOLO 格式组织：

```text
data/football/
├── images/{train,val,test}/
└── labels/{train,val,test}/
```

`data/football.yaml`：

```yaml
path: ./data/football
train: images/train
val: images/val
test: images/test
nc: 2
names: ["player", "football"]
```

训练：

```bash
python main.py --model ultralytics/cfg/models/v10/yolov10n.yaml --data data/football.yaml \
               --epochs 60 --batch 8 --imgsz 640 --lr0 0.001 --amp
```

评估已训练权重（测试集）：

```bash
python main.py --model runs/detect/train/weights/best.pt --data data/football.yaml --test-only
```

断点续训（仅支持 `.pt`）：

```bash
python main.py --model runs/detect/train/weights/last.pt --data data/football.yaml --resume
```

改进模型训练时，将自定义模型配置置于 `ultralytics/cfg/models/v10/`，并用 `--model` 指向该 yaml；`main.py` 会据此从头训练（不加载预训练权重）。

## 数据与许可

- 数据集：Football Player Detection（Roboflow v8 导出），**CC BY 4.0**，不随仓库分发。
- `ultralytics/` 为 Ultralytics YOLO 代码（**AGPL-3.0**），本仓库在其基础上进行修改；修改说明见 `NOTICE.md`。
- 本仓库整体遵循 AGPL-3.0，详见 `LICENSE`。

## 引用

若使用本工作，请引用随附论文：

> YOLOv10-FOD：面向足球比赛场景小目标检测的改进 YOLOv10 模型。
