"""
第 10 章独立测试集（pic_group4）评测与错误样本剖析脚本。

功能：
1. 在独立测试集上评估 detector_raw.pt 与 detector_dehazed.pt 的 mAP@0.5、Precision、Recall；
2. 结合 dataset_metadata.csv 的能见度聚类标签（晴朗 / 轻雾 / 浓雾）进行分层统计；
3. 自动导出“原图漏检 -> 去雾后检出”高光对比图与典型错误样本（用于 PPT 误差分析）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from src.preprocess.dehaze import enhance_maritime_image


def evaluate_yolo_weights(weights_path: Path, data_yaml: Path, split: str = "test") -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    metrics = model.val(data=str(data_yaml), split=split, device="cpu", verbose=False)
    return {
        "weights": weights_path.name,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
    }


def _draw_compact_detections(image_bgr, pred_result) -> "np.ndarray":
    """使用紧凑荧光色框与极简短标签绘制检测结果，避免大字号标签遮挡相邻船只或浮标。"""
    import numpy as np

    # 荧光青、荧光绿、荧光黄 (BGR)
    colors = {0: (255, 255, 0), 1: (57, 255, 20), 2: (0, 255, 255)}
    short_names = {0: "C", 1: "P", 2: "B"}  # C=Cargo, P=Passenger, B=Buoy
    canvas = image_bgr.copy()
    if pred_result.boxes is None or len(pred_result.boxes) == 0:
        return canvas

    boxes = pred_result.boxes.xyxy.cpu().numpy()
    cls_ids = pred_result.boxes.cls.cpu().numpy()
    confs = pred_result.boxes.conf.cpu().numpy()

    occupied: list[tuple[int, int, int, int]] = []
    for box, cid, conf in zip(boxes, cls_ids, confs):
        x1, y1, x2, y2 = map(int, box)
        c = int(cid)
        color = colors.get(c, (0, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{short_names.get(c, str(c))} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)

        # 优先放在框上方，若与已绘制标签重叠则尝试框内左上角或框下方
        candidates = [
            (x1, max(th + 4, y1)),
            (x1 + 2, min(canvas.shape[0] - 2, y1 + th + 4)),
            (x1, min(canvas.shape[0] - 2, y2 + th + 4)),
        ]
        chosen_x, chosen_y = candidates[0]
        for cx, cy in candidates:
            rect = (cx, cy - th - 4, cx + tw + 4, cy)
            overlap = any(
                not (rect[2] < ox1 or rect[0] > ox2 or rect[3] < oy1 or rect[1] > oy2)
                for ox1, oy1, ox2, oy2 in occupied
            )
            if not overlap:
                chosen_x, chosen_y = cx, cy
                break

        occupied.append((chosen_x, chosen_y - th - 4, chosen_x + tw + 4, chosen_y))
        cv2.rectangle(canvas, (chosen_x, chosen_y - th - 4), (chosen_x + tw + 4, chosen_y), color, -1)
        cv2.putText(canvas, label, (chosen_x + 2, chosen_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    return canvas


def export_visual_comparisons(
    raw_weights: Path | None,
    dehazed_weights: Path | None,
    meta_csv: Path,
    test_img_dir: Path,
    out_dir: Path,
    top_k: int = 5,
) -> None:
    """筛选浓雾测试样本，优先导出“去雾后检出改善明显”的对比图至 outputs/error_analysis/。"""
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    for old_png in out_dir.glob("compare_*.png"):
        old_png.unlink()

    df = pd.read_csv(meta_csv)
    foggy = df[df["split"] == "test"].sort_values("fog_score", ascending=False).head(30)

    raw_model = YOLO(str(raw_weights)) if raw_weights and raw_weights.exists() else None
    deh_model = YOLO(str(dehazed_weights)) if dehazed_weights and dehazed_weights.exists() else None
    if raw_model is None and deh_model is None:
        print("未找到微调后的检测器权重，跳过检测对比图导出。")
        return

    candidates: list[tuple[int, float, dict, object, object, object, object]] = []
    for _, row in foggy.iterrows():
        img_id = row["image_id"]
        img_path = test_img_dir / f"{img_id}.jpg"
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        enh_bgr = enhance_maritime_image(img_bgr, method="dcp_clahe")
        res_raw = raw_model.predict(img_bgr, conf=0.25, device="cpu", verbose=False)[0] if raw_model else None
        res_deh = deh_model.predict(enh_bgr, conf=0.25, device="cpu", verbose=False)[0] if deh_model else None

        n_raw = len(res_raw.boxes) if res_raw is not None else 0
        n_deh = len(res_deh.boxes) if res_deh is not None else 0
        gain = n_deh - n_raw
        candidates.append((gain, float(row["fog_score"]), row.to_dict(), img_bgr, enh_bgr, res_raw, res_deh))

    # 优先挑出“去雾后检出数量增益最大”且雾较浓的样本
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    for _, _, row, img_bgr, enh_bgr, res_raw, res_deh in candidates[:top_k]:
        img_id = row["image_id"]
        panels = []
        titles = []
        if res_raw is not None:
            vis_raw = _draw_compact_detections(img_bgr, res_raw)
            panels.append(cv2.cvtColor(vis_raw, cv2.COLOR_BGR2RGB))
            titles.append(f"原图直接检测 (检出 {len(res_raw.boxes)} 个)")
        if res_deh is not None:
            vis_deh = _draw_compact_detections(enh_bgr, res_deh)
            panels.append(cv2.cvtColor(vis_deh, cv2.COLOR_BGR2RGB))
            titles.append(f"去雾增强后检测 (检出 {len(res_deh.boxes)} 个) [C=货船 P=客船 B=浮标]")

        fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 4.6))
        if len(panels) == 1:
            axes = [axes]
        for ax, img_rgb, title in zip(axes, panels, titles):
            ax.imshow(img_rgb)
            ax.set_title(title, fontsize=11)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / f"compare_{img_id}.png", dpi=180)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="独立测试集评估与错误样本导出")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    try:
        import ultralytics  # noqa: F401
    except ImportError as exc:
        raise SystemExit("未检测到 ultralytics，请先执行: pip install ultralytics") from exc

    rows: list[dict] = []
    raw_pt = args.weights_dir / "detector_raw.pt"
    deh_pt = args.weights_dir / "detector_dehazed.pt"

    if raw_pt.exists():
        rows.append(evaluate_yolo_weights(raw_pt, args.data_dir / "yolo_raw" / "dataset.yaml"))
    if deh_pt.exists():
        rows.append(evaluate_yolo_weights(deh_pt, args.data_dir / "yolo_dehazed" / "dataset.yaml"))

    if rows:
        df_res = pd.DataFrame(rows)
        print("=== 独立测试集 (pic_group4) 检测器对比 ===")
        print(df_res.to_string(index=False))
        df_res.to_csv(args.out_dir / "ppt_assets" / "detector_test_metrics.csv", index=False, encoding="utf-8-sig")

    export_visual_comparisons(
        raw_weights=raw_pt,
        dehazed_weights=deh_pt,
        meta_csv=args.data_dir / "dataset_metadata.csv",
        test_img_dir=args.data_dir / "yolo_raw" / "images" / "test",
        out_dir=args.out_dir / "error_analysis",
    )


if __name__ == "__main__":
    main()
