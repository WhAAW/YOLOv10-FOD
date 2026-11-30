import argparse
import gc
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent
DEFAULT_MODEL = REPO / "ultralytics" / "cfg" / "models" / "v10" / "yolov10n.yaml"
DEFAULT_DATA = REPO / "data" / "football.yaml"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train / validate YOLOv10-FOD on the Football Player Detection dataset."
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="模型配置（.yaml）或权重（.pt）；相对路径基于本文件所在目录。",
    )
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA),
        help="数据集 data.yaml 路径；相对路径基于本文件所在目录。",
    )
    parser.add_argument("--epochs", type=int, default=60, help="训练轮数（论文固定 60 轮，不启用早停）")
    parser.add_argument("--batch", type=int, default=8, help="批大小；显存不足时可降至 4")
    parser.add_argument("--imgsz", type=int, default=640, help="训练与推理输入分辨率")
    parser.add_argument("--lr0", type=float, default=0.001, help="初始学习率")
    parser.add_argument("--device", default="", help="训练设备，如 0 或 cpu；留空自动选择")
    parser.add_argument("--workers", type=int, default=4, help="数据加载线程数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--project", default=str(REPO / "runs" / "detect"), help="结果输出目录")
    parser.add_argument("--name", default="train", help="本次运行的子目录名")
    parser.add_argument("--resume", action="store_true", help="从 last.pt 继续训练（仅支持 .pt）")
    parser.add_argument("--deterministic", action="store_true", help="启用确定性训练（速度略慢）")
    parser.add_argument("--no-amp", action="store_true", help="关闭混合精度训练")
    parser.add_argument("--test-only", action="store_true", help="跳过训练，直接评估 --model 指定的权重")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="评估使用的数据划分")
    return parser.parse_args()


def resolve_path(path: str, kind: str) -> Path:
    """把命令行中的相对路径解析为基于仓库根目录的绝对路径，并检查是否存在。"""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (REPO / p).resolve()
    if not p.exists():
        tip = "请先下载模型权重" if kind == "权重" else "请检查 data.yaml 是否存在"
        sys.exit(f"[错误] 找不到{kind}：{p}\n        {tip}")
    return p


def validate(model: YOLO, data: Path, args) -> None:
    metrics = model.val(
        data=str(data),
        split=args.split,
        imgsz=args.imgsz,
        batch=1,
        device=args.device,
        project=args.project,
        name=f"{args.name}-{args.split}",
        plots=True,
    )

    print("\n===== 评估结果 =====")
    print(f"数据划分 : {args.split}")
    print(f"精确率 P : {metrics.box.mp:.4f}")
    print(f"召回率 R : {metrics.box.mr:.4f}")
    print(f"mAP@0.5  : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95 : {metrics.box.map:.4f}")

    ap_index, ap50, ap = metrics.box.ap_class_index, metrics.box.ap50, metrics.box.ap
    if len(ap_index) > 0:
        print("\n各类别指标：")
        for idx, m50, m in zip(ap_index, ap50, ap):
            print(f"  {model.names[int(idx)]:<10s} mAP@0.5 = {m50:.4f}  mAP@0.5:0.95 = {m:.4f}")


def main() -> None:
    args = parse_args()

    model_path = resolve_path(args.model, "模型配置" if args.model.endswith(".yaml") else "权重")
    data_path = resolve_path(args.data, "数据集")

    if args.resume and model_path.suffix.lower() != ".pt":
        sys.exit("[错误] --resume 只支持 .pt 权重；用 yaml 配置无法恢复训练进度")
    if args.test_only and model_path.suffix.lower() != ".pt":
        sys.exit("[错误] --test-only 需要已训练的 .pt 权重，不能用 yaml 配置")

    model = YOLO(str(model_path))
    model.info()

    if not args.test_only:
        print(f"\n[训练] 模型={model_path.name}  数据={data_path}  epochs={args.epochs}  imgsz={args.imgsz}")
        model.train(
            data=str(data_path),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            lr0=args.lr0,
            device=args.device,
            workers=args.workers,
            seed=args.seed,
            deterministic=args.deterministic,
            amp=not args.no_amp,
            project=args.project,
            name=args.name,
            exist_ok=True,
            resume=args.resume,
            plots=True,
        )
        model.info()

    validate(model, data_path, args)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
