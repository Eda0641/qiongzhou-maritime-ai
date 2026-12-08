"""
琼州海峡数据集探索性数据分析（EDA）与能见度 K-means 聚类脚本。

输出可直接用于 PPT 汇报的高清图表（保存至 outputs/ppt_assets/）：
1. class_distribution.png: Train/Val/Test 三类目标数量分布（揭示类别不平衡）
2. bbox_area_boxplot.png: 三类目标像素面积分布（证明 Buoy 属于极小目标）
3. visibility_kmeans.png: 基于第 6 章 K-means 聚类的海事监控能见度分布（晴朗/轻雾/浓雾）
4. dehaze_comparison_sample.png: 浓雾图像去雾前后视觉对比
"""

from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.preprocess.dehaze import enhance_maritime_image

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLASSES = ["Cargo_ship", "Passenger_ship", "Buoy"]
CLASS_LABELS_ZH = ["货船 (Cargo)", "客船 (Passenger)", "小型浮标 (Buoy)"]


def read_metadata_csv(meta_path: Path) -> list[dict]:
    with open(meta_path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_metadata_csv(meta_path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(meta_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_class_distribution(rows: list[dict], out_dir: Path) -> None:
    """绘制 Train / Val / Test 三类目标框数量对比图。"""
    splits = ["train", "val", "test"]
    counts = {s: [0, 0, 0] for s in splits}
    for r in rows:
        s = r["split"]
        if s in counts:
            counts[s][0] += int(r["num_cargo"])
            counts[s][1] += int(r["num_passenger"])
            counts[s][2] += int(r["num_buoy"])

    x = np.arange(len(splits))
    width = 0.25
    colors = ["#2b5c8f", "#3e9b8f", "#e07a3f"]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i in range(3):
        vals = [counts[s][i] for s in splits]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=CLASS_LABELS_ZH[i], color=colors[i])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_title("琼州海峡数据集各划分目标框数量分布", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_xlabel("数据集划分")
    ax.set_ylabel("标注目标框数量")
    ax.legend(title="目标类别")
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=200)
    plt.close()


def plot_bbox_area_distribution(yolo_raw_dir: Path, out_dir: Path) -> None:
    """统计并绘制三类目标相对面积分布箱线图，直观呈现 Buoy 的小目标特性。"""
    data_by_cls: list[list[float]] = [[], [], []]
    for lbl_file in (yolo_raw_dir / "labels").rglob("*.txt"):
        for line in lbl_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            area_pct = float(parts[3]) * float(parts[4]) * 100.0
            if 0 <= cid < 3:
                data_by_cls[cid].append(area_pct)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bp = ax.boxplot(data_by_cls, labels=CLASS_LABELS_ZH, patch_artist=True, showfliers=False)
    colors = ["#2b5c8f", "#3e9b8f", "#e07a3f"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    ax.set_title("三类目标在画面中的占比分布（剔除离群点）", fontsize=13, fontweight="bold")
    ax.set_ylabel("目标框占整张图面积比例 (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "bbox_area_boxplot.png", dpi=200)
    plt.close()


def run_visibility_kmeans(rows: list[dict], out_dir: Path) -> list[dict]:
    """使用第 6 章 K-means 对所有监控图像的对比度与暗通道均值进行能见度聚类。"""
    contrast = np.array([float(r["contrast_std"]) for r in rows])
    dark_mean = np.array([float(r["dark_channel_mean"]) for r in rows])
    fog_scores = np.array([float(r["fog_score"]) for r in rows])

    features = np.column_stack([contrast, dark_mean])
    scaled = StandardScaler().fit_transform(features)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled)

    cluster_means = {c: float(fog_scores[clusters == c].mean()) for c in (0, 1, 2)}
    order = sorted(cluster_means.keys(), key=lambda c: cluster_means[c])
    label_map = {order[0]: "晴朗 (Clear)", order[1]: "轻雾 (Light Fog)", order[2]: "浓雾 (Heavy Fog)"}

    updated_rows: list[dict] = []
    for r, c in zip(rows, clusters):
        nr = dict(r)
        nr["visibility_cluster"] = label_map[int(c)]
        updated_rows.append(nr)

    fig, ax = plt.subplots(figsize=(8, 5))
    palette = {"晴朗 (Clear)": "#2a9d8f", "轻雾 (Light Fog)": "#e9c46a", "浓雾 (Heavy Fog)": "#e76f51"}
    for label, color in palette.items():
        mask = np.array([r["visibility_cluster"] == label for r in updated_rows])
        ax.scatter(
            contrast[mask],
            dark_mean[mask],
            label=f"{label} (n={int(mask.sum())})",
            alpha=0.6,
            s=22,
            c=color,
        )
    ax.set_title("基于 K-means 的琼州海峡监控画面能见度聚类（第 6 章）", fontsize=13, fontweight="bold")
    ax.set_xlabel("图像灰度对比度标准差 (Contrast Std)")
    ax.set_ylabel("暗通道均值 (Dark Channel Mean)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / "visibility_kmeans.png", dpi=200)
    plt.close()
    return updated_rows


def save_dehaze_demo_figure(rows: list[dict], yolo_raw_dir: Path, out_dir: Path) -> None:
    """挑选测试集中雾最浓的一张图片，生成去雾前后对比图供 PPT 展示。"""
    test_rows = [r for r in rows if r["split"] == "test"]
    if not test_rows:
        return
    test_rows.sort(key=lambda r: float(r["fog_score"]), reverse=True)
    top_row = test_rows[0]
    img_path = yolo_raw_dir / "images" / "test" / f"{top_row['image_id']}.jpg"
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return

    enh_bgr = enhance_maritime_image(img_bgr, method="dcp_clahe")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"原始监控图像 (fog_score={top_row['fog_score']})", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB))
    axes[1].set_title("暗通道 + CLAHE 去雾增强后", fontsize=12)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / "dehaze_comparison_sample.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="琼州海峡数据 EDA 与 K-means 能见度分析")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ppt_assets"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.data_dir / "dataset_metadata.csv"
    rows = read_metadata_csv(meta_path)

    plot_class_distribution(rows, args.out_dir)
    plot_bbox_area_distribution(args.data_dir / "yolo_raw", args.out_dir)
    clustered_rows = run_visibility_kmeans(rows, args.out_dir)
    write_metadata_csv(meta_path, clustered_rows)
    save_dehaze_demo_figure(clustered_rows, args.data_dir / "yolo_raw", args.out_dir)

    summary = collections.Counter((r["split"], r["visibility_cluster"]) for r in clustered_rows)
    print("EDA 图表已生成至:", args.out_dir.resolve())
    for k in sorted(summary.keys()):
        print(f"  {k[0]} | {k[1]}: {summary[k]} 张")


if __name__ == "__main__":
    main()
