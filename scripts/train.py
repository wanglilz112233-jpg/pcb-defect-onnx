"""
YOLOv8n 训练脚本 (train.py)
用途：在云端 GPU（如 AutoDL）上训练 PCB 缺陷检测基线模型。
运行方式：
  python scripts/train.py
  # 也可以自定义参数，例如：
  python scripts/train.py --epochs 100 --batch 16 --imgsz 640
"""

import argparse
from pathlib import Path
import shutil

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="训练 YOLOv8n PCB 缺陷检测模型")
    parser.add_argument("--data", type=str, default="configs/pcb.yaml", help="数据集配置文件")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="预训练权重（默认最轻量的 yolov8n.pt）")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图片尺寸")
    parser.add_argument("--batch", type=int, default=16, help="每次喂给显卡的图片数（显存够大可调 32）")
    parser.add_argument("--device", type=str, default="0", help="GPU 编号；没有 GPU 时填 cpu")
    parser.add_argument("--name", type=str, default="yolov8n_pcb_baseline", help="实验名称")
    args = parser.parse_args()

    print("=" * 55)
    print("开始训练 PCB 缺陷检测模型")
    print(f"模型={args.model} | 轮数={args.epochs} | 尺寸={args.imgsz} | batch={args.batch}")
    print("=" * 55)

    # 1. 加载预训练模型（迁移学习，比从零训练快得多、效果好得多）
    model = YOLO(args.model)

    # 2. 启动训练（结果自动保存到 runs/detect/<name>/）
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=4,
        patience=25,       # 连续 25 轮没提升就自动早停，省钱！
        project="runs/detect",
        name=args.name,
        exist_ok=True,
        verbose=True,
    )

    # 3. 把最好的权重单独复制到 weights/best.pt，方便后续导出 ONNX 和下载
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    weights_dir = Path("weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    target_pt = weights_dir / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, target_pt)
        print("=" * 55)
        print(f"训练完成！最佳权重已复制到: {target_pt.resolve()}")
        print(f"训练曲线与指标保存在: {Path(results.save_dir).resolve()}")
        print("=" * 55)
    else:
        print("警告：未找到 best.pt，请检查训练日志。")


if __name__ == "__main__":
    main()
