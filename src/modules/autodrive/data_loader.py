"""
数据集与路径辅助函数
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import AUTODRIVE_CONFIG


def get_processed_paths() -> Dict[str, Path]:
    """返回 images/labels 各 split 的 Path"""
    base_images = Path(AUTODRIVE_CONFIG["processed_image_path"])
    base_labels = Path(AUTODRIVE_CONFIG["processed_label_path"])
    return {
        "train_images": base_images / "train",
        "val_images": base_images / "val",
        "test_images": base_images / "test",
        "train_labels": base_labels / "train",
        "val_labels": base_labels / "val",
        "test_labels": base_labels / "test",
    }


def load_dataset_statistics() -> Optional[Dict[str, Any]]:
    """读取 dataset_stats.json（若存在）"""
    stats_path = Path(AUTODRIVE_CONFIG["processed_path"]) / "dataset_stats.json"
    if not stats_path.exists():
        return None

    with stats_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_processed_structure() -> None:
    """确保 processed 目录结构存在"""
    for path in get_processed_paths().values():
        path.mkdir(parents=True, exist_ok=True)

