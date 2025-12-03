"""
KITTI -> YOLO 标签转换脚本
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import AUTODRIVE_CONFIG
from src.modules.autodrive.data_loader import (
    ensure_processed_structure,
    get_processed_paths,
)


KITTI_CLASSES = AUTODRIVE_CONFIG["classes"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(KITTI_CLASSES)}
IGNORE_CLASSES = set(AUTODRIVE_CONFIG.get("ignore_classes", []))


@dataclass
class Annotation:
    class_name: str
    class_id: int
    yolo_line: str


def convert_kitti_to_yolo(
    val_split: float | None = None,
    test_split: float | None = None,
) -> Dict[str, Dict[str, int]]:
    """
    将 KITTI 标签转换为 YOLO txt 文件，并按 train/val/test 划分。

    Returns:
        dataset_stats: 各划分的图像/标注数量与类别统计
    """
    val_split = val_split if val_split is not None else AUTODRIVE_CONFIG["val_split"]
    test_split = test_split if test_split is not None else AUTODRIVE_CONFIG["test_split"]

    raw_image_dir = Path(AUTODRIVE_CONFIG["raw_image_path"])
    raw_label_dir = Path(AUTODRIVE_CONFIG["raw_label_path"])
    processed_paths = get_processed_paths()
    ensure_processed_structure()

    image_files = sorted(raw_image_dir.glob("*.png"))
    if not image_files:
        raise FileNotFoundError(f"在 {raw_image_dir} 未找到任何 PNG 图像，请确认数据集已解压。")

    rng = random.Random(AUTODRIVE_CONFIG.get("split_seed", 42))
    rng.shuffle(image_files)

    total = len(image_files)
    val_count = int(total * val_split)
    test_count = int(total * test_split)
    train_count = total - val_count - test_count

    split_boundaries = {
        "train": train_count,
        "val": train_count + val_count,
    }

    stats_template = {
        "images": 0,
        "annotations": 0,
        "class_distribution": {cls: 0 for cls in KITTI_CLASSES},
    }
    stats = {
        "total_images": total,
        "splits": {
            "train": json.loads(json.dumps(stats_template)),
            "val": json.loads(json.dumps(stats_template)),
            "test": json.loads(json.dumps(stats_template)),
        },
        "classes": KITTI_CLASSES,
        "config": {
            "val_split": val_split,
            "test_split": test_split,
        },
    }

    for idx, image_path in enumerate(image_files):
        if idx < split_boundaries["train"]:
            split = "train"
        elif idx < split_boundaries["val"]:
            split = "val"
        else:
            split = "test"

        label_path = raw_label_dir / f"{image_path.stem}.txt"
        annotations = parse_kitti_label(label_path, image_path)

        copy_image(image_path, processed_paths[f"{split}_images"])
        save_label_file(annotations, processed_paths[f"{split}_labels"] / f"{image_path.stem}.txt")

        split_stats = stats["splits"][split]
        split_stats["images"] += 1
        split_stats["annotations"] += len(annotations)
        for ann in annotations:
            split_stats["class_distribution"][ann.class_name] += 1

    save_dataset_stats(stats)
    write_yolo_yaml()
    return stats


def parse_kitti_label(label_path: Path, image_path: Path) -> List[Annotation]:
    """读取单个 KITTI 标签文件并返回 YOLO 注释"""
    annotations: List[Annotation] = []
    if not label_path.exists():
        return annotations

    with Image.open(image_path) as img:
        width, height = img.size

    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            obj_class = parts[0]
            if obj_class in IGNORE_CLASSES or obj_class not in CLASS_TO_ID:
                continue

            xmin, ymin, xmax, ymax = map(float, parts[4:8])
            xmin = max(0.0, min(xmin, width - 1))
            ymin = max(0.0, min(ymin, height - 1))
            xmax = max(0.0, min(xmax, width - 1))
            ymax = max(0.0, min(ymax, height - 1))
            bbox_w = xmax - xmin
            bbox_h = ymax - ymin
            if bbox_w <= 0 or bbox_h <= 0:
                continue

            x_center = (xmin + xmax) / 2 / width
            y_center = (ymin + ymax) / 2 / height
            bbox_w_norm = bbox_w / width
            bbox_h_norm = bbox_h / height

            class_id = CLASS_TO_ID[obj_class]
            yolo_line = f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_w_norm:.6f} {bbox_h_norm:.6f}"
            annotations.append(Annotation(obj_class, class_id, yolo_line))

    return annotations


def copy_image(src: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / src.name)


def save_label_file(annotations: List[Annotation], dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [ann.yolo_line for ann in annotations]
    dst_path.write_text("\n".join(lines), encoding="utf-8")


def save_dataset_stats(stats: Dict[str, Dict]) -> None:
    stats_path = Path(AUTODRIVE_CONFIG["processed_path"]) / "dataset_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def write_yolo_yaml() -> None:
    """根据当前配置生成 YOLO data.yaml"""
    yaml_path = Path(AUTODRIVE_CONFIG["yolo_data_yaml"])
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    base_path = Path(AUTODRIVE_CONFIG["processed_path"]).as_posix()

    lines = [
        f"path: {base_path}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for idx, name in enumerate(KITTI_CLASSES):
        lines.append(f"  {idx}: {name}")

    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    # 支持直接运行脚本时的路径修复
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if BASE_DIR not in sys.path:
        sys.path.insert(0, BASE_DIR)
    stats = convert_kitti_to_yolo()
    print("✅ 标签转换完成：")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

