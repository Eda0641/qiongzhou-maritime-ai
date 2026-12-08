"""
第 5–6 章基线实验：手工视觉特征 + PCA 降维 + 决策树 / SVM 分类。

从 data/patches/ 读取裁剪后的三类目标切片（Cargo_ship / Passenger_ship / Buoy），
提取 HSV/RGB 颜色直方图与梯度边缘统计特征：
1. 使用 PCA 将高维特征降至 2 维并绘制散点分布图（第 6 章）；
2. 训练 DecisionTree 与 SVM（第 5 章）作为传统机器学习基线；
3. 在独立 test 切片上评估准确率、F1 与混淆矩阵，保存模型与图表。
"""

from __future__ import annotations

import argparse
import csv
import pickle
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
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLASSES = ["Cargo_ship", "Passenger_ship", "Buoy"]


def extract_patch_features(img_bgr: np.ndarray) -> np.ndarray:
    """提取目标切片的颜色直方图 + 纵横比 + Sobel 边缘强度统计特征（共 54 维）。"""
    h, w = img_bgr.shape[:2]
    aspect_ratio = w / max(1, h)
    resized = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    hist_h /= hist_h.sum() + 1e-6
    hist_s /= hist_s.sum() + 1e-6
    hist_v /= hist_v.sum() + 1e-6

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)

    stats = np.array(
        [
            aspect_ratio,
            float(np.mean(gray)) / 255.0,
            float(np.std(gray)) / 255.0,
            float(np.mean(mag)) / 255.0,
            float(np.std(mag)) / 255.0,
            float(np.log1p(w * h)) / 12.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([hist_h, hist_s, hist_v, stats]).astype(np.float32)


def load_patch_split(patches_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """加载指定划分的目标切片特征矩阵与标签向量。"""
    feats: list[np.ndarray] = []
    labels: list[int] = []
    for cid, cls_name in enumerate(CLASSES):
        cls_dir = patches_dir / split / cls_name
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.glob("*.jpg")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            feats.append(extract_patch_features(img))
            labels.append(cid)
    return np.vstack(feats), np.array(labels, dtype=np.int64)


def plot_pca_projection(x_train: np.ndarray, y_train: np.ndarray, out_dir: Path) -> None:
    """使用 PCA 将 54 维手工特征降至 2 维可视化（第 6 章）。"""
    scaled = StandardScaler().fit_transform(x_train)
    pca = PCA(n_components=2, random_state=42)
    pts = pca.fit_transform(scaled)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = ["#2b5c8f", "#3e9b8f", "#e07a3f"]
    for cid, (cls_name, color) in enumerate(zip(CLASSES, colors)):
        mask = y_train == cid
        ax.scatter(pts[mask, 0], pts[mask, 1], label=cls_name, alpha=0.55, s=18, c=color)
    var_ratio = pca.explained_variance_ratio_
    ax.set_title(
        f"手工特征 PCA 二维投影 (累计解释方差: {(var_ratio[0] + var_ratio[1]) * 100:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "pca_feature_projection.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="第 5–6 章传统机器学习基线实验")
    parser.add_argument("--patches-dir", type=Path, default=Path("data/patches"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ppt_assets"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.weights_dir.mkdir(parents=True, exist_ok=True)

    print("正在加载目标切片并提取手工特征...")
    x_train, y_train = load_patch_split(args.patches_dir, "train")
    x_test, y_test = load_patch_split(args.patches_dir, "test")
    print(f"  Train 切片: {len(y_train)}, Test 切片: {len(y_test)}")

    plot_pca_projection(x_train, y_train, args.out_dir)

    models = {
        "DecisionTree (第5章)": Pipeline(
            [("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(max_depth=8, random_state=42))]
        ),
        "SVM-RBF (第5章)": Pipeline(
            [("scaler", StandardScaler()), ("clf", SVC(C=2.0, kernel="rbf", probability=True, random_state=42))]
        ),
    }

    results: list[dict] = []
    best_name, best_f1, best_pipe, best_pred = "", -1.0, None, None

    for name, pipe in models.items():
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        acc = accuracy_score(y_test, pred)
        macro_f1 = f1_score(y_test, pred, average="macro")
        results.append({"model": name, "test_accuracy": round(acc, 4), "test_macro_f1": round(macro_f1, 4)})
        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}")
        print(classification_report(y_test, pred, target_names=CLASSES, digits=4))
        if macro_f1 > best_f1:
            best_name, best_f1, best_pipe, best_pred = name, macro_f1, pipe, pred

    if best_pipe is not None and best_pred is not None:
        with open(args.weights_dir / "ml_baseline.pkl", "wb") as f:
            pickle.dump(best_pipe, f)

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_test, best_pred, display_labels=CLASSES, cmap="Blues", ax=ax
        )
        ax.set_title(f"传统基线最优模型混淆矩阵 ({best_name})")
        plt.tight_layout()
        plt.savefig(args.out_dir / "ml_baseline_cm.png", dpi=200)
        plt.close()

    with open(args.out_dir / "ml_baseline_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "test_accuracy", "test_macro_f1"])
        writer.writeheader()
        writer.writerows(results)
    print(f"传统机器学习基线结果已保存至 {args.out_dir}")


if __name__ == "__main__":
    main()
