"""
第 7–8 章核心模型：PyTorch 自建轻量 CNN 分类器（琼州海峡三类目标切片识别）。

设计目的：
1. 直接对应教材第 8 章（卷积、池化、BatchNorm、ReLU、损失函数与反向传播）；
2. 输入尺寸 64x64，在普通笔记本 CPU 上约 1–2 分钟即可完成训练；
3. 与第 5 章 SVM/决策树形成清晰对比，定量证明卷积网络自动提取空间特征的优势。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLASSES = ["Cargo_ship", "Passenger_ship", "Buoy"]


class MaritimePatchCNN(nn.Module):
    """自建 3 层卷积 + 自适应池化轻量 CNN（贴合第 8 章网络结构）。"""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return acc, macro_f1, all_labels, all_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="第 8 章自建 CNN 三分类训练与评估")
    parser.add_argument("--patches-dir", type=Path, default=Path("data/patches"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ppt_assets"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.weights_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    train_tf = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(args.patches_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(args.patches_dir / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(args.patches_dir / "test", transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = MaritimePatchCNN(num_classes=len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history: list[dict] = []
    best_val_f1 = -1.0
    best_ckpt = args.weights_dir / "custom_cnn.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)

        avg_loss = total_loss / len(train_ds)
        val_acc, val_f1, _, _ = evaluate_loader(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_acc": val_acc, "val_f1": val_f1})
        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({"model_state": model.state_dict(), "classes": train_ds.classes}, best_ckpt)

    print(f"训练耗时: {time.time() - t0:.1f} 秒")

    # 加载验证集最优权重在测试集上盲测
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_acc, test_f1, y_true, y_pred = evaluate_loader(model, test_loader, device)
    print(f"\n=== 自建 CNN 测试集最终表现 ===")
    print(f"Test Accuracy: {test_acc:.4f} | Test Macro-F1: {test_f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=train_ds.classes, digits=4))

    # 绘制训练曲线
    epochs_x = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_accs = [h["val_acc"] for h in history]
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.plot(epochs_x, train_losses, "o-", color="#e76f51", label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CrossEntropy Loss", color="#e76f51")
    ax2 = ax1.twinx()
    ax2.plot(epochs_x, val_accs, "s-", color="#2a9d8f", label="Val Accuracy")
    ax2.set_ylabel("Validation Accuracy", color="#2a9d8f")
    plt.title("第 8 章自建 CNN 训练收敛曲线", fontsize=12, fontweight="bold")
    fig.tight_layout()
    plt.savefig(args.out_dir / "custom_cnn_training_curve.png", dpi=200)
    plt.close()

    # 绘制混淆矩阵
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=train_ds.classes, cmap="Greens", ax=ax
    )
    ax.set_title("自建 CNN 测试集混淆矩阵")
    plt.tight_layout()
    plt.savefig(args.out_dir / "custom_cnn_cm.png", dpi=200)
    plt.close()

    with open(args.out_dir / "custom_cnn_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "test_accuracy", "test_macro_f1"])
        writer.writeheader()
        writer.writerow({"model": "Custom-CNN (第8章)", "test_accuracy": round(test_acc, 4), "test_macro_f1": round(test_f1, 4)})


if __name__ == "__main__":
    main()
