"""
第 10、12–13 章核心检测模型微调脚本：基于预训练 YOLOv8n 的琼州海峡目标检测。

支持两组消融对比实验：
- mode='raw'：使用原始图像直接微调
- mode='dehazed'：使用暗通道 + CLAHE 去雾增强后的数据集微调

无独立显卡用户建议：
将 data/yolo_raw 与 data/yolo_dehazed 上传至 Kaggle / 百度飞桨 AI Studio / Colab，
设置 --device 0 --epochs 60 运行约 30 分钟，再将生成的 weights/*.pt 放回本地 weights/ 目录。
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8n 琼州海峡港口目标检测微调")
    parser.add_argument("--mode", choices=["raw", "dehazed"], default="dehazed", help="选择原始图或去雾图数据集")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="预训练基础权重")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu", help="GPU 填 '0'，无独显填 'cpu'")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "未检测到 ultralytics，请先执行: pip install ultralytics"
        ) from exc

    data_yaml = Path(f"data/yolo_{args.mode}/dataset.yaml").resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"找不到 {data_yaml}，请先运行 src/preprocess/prepare_data.py")

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"qiongzhou_{args.mode}"

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/detect",
        name=run_name,
        exist_ok=True,
        seed=42,
        patience=15,
    )

    best_pt = Path("runs/detect") / run_name / "weights" / "best.pt"
    if best_pt.exists():
        target_pt = args.weights_dir / f"detector_{args.mode}.pt"
        shutil.copy2(best_pt, target_pt)
        print(f"最优权重已归档至: {target_pt.resolve()}")


if __name__ == "__main__":
    main()
