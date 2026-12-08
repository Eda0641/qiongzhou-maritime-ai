"""
琼州海峡港口数据集一键清洗、8:2 划分与格式转换脚本。

功能：
1. 从 D:\\Desktop\\project1 的 4 个 zip 包读取图片与 Pascal VOC (.xml) 标注；
2. 自动过滤缺失 .xml 的无效图片（如 pic_group1 中的 1 张与 pic_group4 中的 2 张）；
3. 将 pic_group1/2/3 按固定随机种子 8:2 划分为 train / val，pic_group4 严格作为 test；
4. 生成 YOLO 格式目录（data/yolo_raw 和可选的去雾版 data/yolo_dehazed）与 dataset.yaml；
5. 同步裁剪目标小图块保存到 data/patches/，用于第 5–8 章传统机器学习与自建 CNN 分类对比实验。
"""

from __future__ import annotations

import argparse
import csv
import random
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.preprocess.dehaze import enhance_maritime_image, estimate_fog_metrics

CLASSES = ["Cargo_ship", "Passenger_ship", "Buoy"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}


def parse_voc_xml(xml_bytes: bytes) -> tuple[int, int, list[tuple[int, int, int, int, int]]]:
    """解析 VOC XML，返回 (width, height, [(cls_id, xmin, ymin, xmax, ymax), ...])。"""
    root = ET.fromstring(xml_bytes)
    size = root.find("size")
    width = int(size.findtext("width"))
    height = int(size.findtext("height"))

    boxes: list[tuple[int, int, int, int, int]] = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in CLASS_TO_ID:
            continue
        bnd = obj.find("bndbox")
        xmin = max(0, int(float(bnd.findtext("xmin"))))
        ymin = max(0, int(float(bnd.findtext("ymin"))))
        xmax = min(width, int(float(bnd.findtext("xmax"))))
        ymax = min(height, int(float(bnd.findtext("ymax"))))
        if xmax <= xmin or ymax <= ymin:
            continue
        boxes.append((CLASS_TO_ID[name], xmin, ymin, xmax, ymax))
    return width, height, boxes


def box_to_yolo_line(cls_id: int, xmin: int, ymin: int, xmax: int, ymax: int, w: int, h: int) -> str:
    """将像素框转换为 YOLO 归一化标注行。"""
    cx = ((xmin + xmax) / 2.0) / w
    cy = ((ymin + ymax) / 2.0) / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def collect_pairs_from_zip(zip_path: Path) -> list[dict]:
    """读取单个 zip 包内配对成功的 (jpg, xml) 索引。"""
    pairs: list[dict] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        jpg_map: dict[str, str] = {}
        xml_map: dict[str, str] = {}
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            p = Path(member)
            ext = p.suffix.lower()
            if ext == ".jpg":
                jpg_map[p.stem] = member
            elif ext == ".xml":
                xml_map[p.stem] = member

        common_stems = sorted(set(jpg_map.keys()) & set(xml_map.keys()))
        skipped_jpg = len(set(jpg_map.keys()) - set(xml_map.keys()))
        print(f"  [{zip_path.name}] 有效配对: {len(common_stems)} 张, 过滤无标注图: {skipped_jpg} 张")

        for stem in common_stems:
            pairs.append(
                {
                    "zip_path": zip_path,
                    "group": zip_path.stem,
                    "stem": stem,
                    "jpg_member": jpg_map[stem],
                    "xml_member": xml_map[stem],
                }
            )
    return pairs


def save_split_items(
    items: list[dict],
    split_name: str,
    raw_root: Path,
    dehazed_root: Path | None,
    patches_root: Path | None,
    max_patches_per_split: int = 1200,
    dehaze_method: str = "dcp_clahe",
) -> list[dict]:
    """将指定划分的样本写入 YOLO 目录，并记录元数据与可选裁剪图块。"""
    raw_img_dir = raw_root / "images" / split_name
    raw_lbl_dir = raw_root / "labels" / split_name
    raw_img_dir.mkdir(parents=True, exist_ok=True)
    raw_lbl_dir.mkdir(parents=True, exist_ok=True)

    if dehazed_root is not None:
        deh_img_dir = dehazed_root / "images" / split_name
        deh_lbl_dir = dehazed_root / "labels" / split_name
        deh_img_dir.mkdir(parents=True, exist_ok=True)
        deh_lbl_dir.mkdir(parents=True, exist_ok=True)

    if patches_root is not None:
        for cls_name in CLASSES:
            (patches_root / split_name / cls_name).mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict] = []
    patch_count = 0

    # 按 zip 分组打开，避免频繁开关压缩包
    by_zip: dict[Path, list[dict]] = {}
    for item in items:
        by_zip.setdefault(item["zip_path"], []).append(item)

    for zpath, group_items in by_zip.items():
        with zipfile.ZipFile(zpath, "r") as zf:
            for item in group_items:
                safe_name = f"{item['group']}__{item['stem'].replace(' ', '_')}"
                jpg_bytes = zf.read(item["jpg_member"])
                xml_bytes = zf.read(item["xml_member"])

                img_arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    continue

                h, w = img_bgr.shape[:2]
                _, _, boxes = parse_voc_xml(xml_bytes)
                if not boxes:
                    continue

                yolo_text = "\n".join(
                    box_to_yolo_line(cid, x1, y1, x2, y2, w, h) for cid, x1, y1, x2, y2 in boxes
                )

                # 写入原始 YOLO 数据集
                (raw_img_dir / f"{safe_name}.jpg").write_bytes(jpg_bytes)
                (raw_lbl_dir / f"{safe_name}.txt").write_text(yolo_text, encoding="utf-8")

                # 计算雾浓度指标
                fog = estimate_fog_metrics(img_bgr)
                metadata_rows.append(
                    {
                        "image_id": safe_name,
                        "split": split_name,
                        "source_group": item["group"],
                        "width": w,
                        "height": h,
                        "num_boxes": len(boxes),
                        "num_cargo": sum(1 for b in boxes if b[0] == 0),
                        "num_passenger": sum(1 for b in boxes if b[0] == 1),
                        "num_buoy": sum(1 for b in boxes if b[0] == 2),
                        **fog,
                    }
                )

                # 可选写入去雾增强版本 YOLO 数据集
                if dehazed_root is not None:
                    enh_bgr = enhance_maritime_image(img_bgr, method=dehaze_method)
                    cv2.imwrite(str(deh_img_dir / f"{safe_name}.jpg"), enh_bgr)
                    (deh_lbl_dir / f"{safe_name}.txt").write_text(yolo_text, encoding="utf-8")

                # 裁剪目标图块用于第 5–8 章分类对比实验
                if patches_root is not None and patch_count < max_patches_per_split:
                    for b_idx, (cid, x1, y1, x2, y2) in enumerate(boxes):
                        if patch_count >= max_patches_per_split:
                            break
                        if (x2 - x1) < 12 or (y2 - y1) < 12:
                            continue
                        crop = img_bgr[y1:y2, x1:x2]
                        cls_name = CLASSES[cid]
                        patch_path = patches_root / split_name / cls_name / f"{safe_name}_{b_idx}.jpg"
                        cv2.imwrite(str(patch_path), crop)
                        patch_count += 1

    return metadata_rows


def write_yolo_yaml(dataset_dir: Path) -> None:
    """生成 Ultralytics YOLO 所需的 dataset.yaml。"""
    cfg = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASSES),
        "names": CLASSES,
    }
    (dataset_dir / "dataset.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="琼州海峡数据集清洗、8:2划分与格式转换")
    parser.add_argument("--source-dir", type=Path, default=Path(r"D:\Desktop\project1"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-dehazed", action="store_true", help="跳过生成去雾版全量数据集以加快预处理")
    args = parser.parse_args()

    print("=== 步骤 1/4：扫描并配对 4 个压缩包 ===")
    train_pool: list[dict] = []
    for idx in (1, 2, 3):
        train_pool.extend(collect_pairs_from_zip(args.source_dir / f"pic_group{idx}.zip"))
    test_items = collect_pairs_from_zip(args.source_dir / "pic_group4.zip")

    rng = random.Random(args.seed)
    rng.shuffle(train_pool)
    val_size = int(len(train_pool) * args.val_ratio)
    val_items = train_pool[:val_size]
    train_items = train_pool[val_size:]

    print(f"\n=== 步骤 2/4：划分结果 (seed={args.seed}) ===")
    print(f"  Train (1+2+3 的 80%): {len(train_items)} 张")
    print(f"  Val   (1+2+3 的 20%): {len(val_items)} 张")
    print(f"  Test  (独立 pic_group4): {len(test_items)} 张")

    raw_root = args.out_dir / "yolo_raw"
    dehazed_root = None if args.skip_dehazed else (args.out_dir / "yolo_dehazed")
    patches_root = args.out_dir / "patches"

    print("\n=== 步骤 3/4：导出 YOLO 数据集、去雾对比集与目标切片 ===")
    all_meta: list[dict] = []
    for split_name, items in [("train", train_items), ("val", val_items), ("test", test_items)]:
        print(f"  正在处理 {split_name} ({len(items)} 张)...")
        all_meta.extend(
            save_split_items(items, split_name, raw_root, dehazed_root, patches_root)
        )

    write_yolo_yaml(raw_root)
    if dehazed_root is not None:
        write_yolo_yaml(dehazed_root)

    meta_csv = args.out_dir / "dataset_metadata.csv"
    if all_meta:
        with open(meta_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_meta[0].keys()))
            writer.writeheader()
            writer.writerows(all_meta)

    print(f"\n=== 步骤 4/4：完成！元数据已保存至 {meta_csv} ===")


if __name__ == "__main__":
    main()
