"""
训练结果与状态工具
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Any

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import AUTODRIVE_CONFIG


def load_autodrive_training_results() -> Dict[str, Any]:
    """读取训练结果 JSON（若不存在则返回空 dict）"""
    results_path = Path(AUTODRIVE_CONFIG["training_results_path"])
    if not results_path.exists():
        return {}

    with results_path.open("r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}


def save_autodrive_training_results(results: Dict[str, Any]) -> None:
    """写入训练结果 JSON"""
    results_path = Path(AUTODRIVE_CONFIG["training_results_path"])
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

