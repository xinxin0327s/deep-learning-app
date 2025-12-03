"""
YOLOv8 训练脚本（场景5）

默认使用较小的 YOLOv8 模型（n/s）以缩短训练时间，
可通过函数参数或命令行切换。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from ultralytics import YOLO  # type: ignore

from src.config import AUTODRIVE_CONFIG
from .data_loader import ensure_processed_structure
from .training_utils import (
    load_autodrive_training_results,
    save_autodrive_training_results,
)


def train_yolov8(
    model_size: str = "n",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    image_size: Optional[int] = None,
    workers: Optional[int] = None,
    project_name: str = "autodrive_yolo",
) -> Dict[str, Any]:
    """
    训练 YOLOv8 模型并返回关键指标。

    Args:
        model_size: 'n'/'s'/'m'/'l'/'x'
        epochs: 迭代次数，默认取 config 中 epochs 与 40 的较小值
        batch_size: 单次迭代 batch，大图像时可以减小
        image_size: 输入尺寸，默认使用 AUTODRIVE_CONFIG['image_size']
        project_name: Ultralytics 运行日志的项目名称
    """

    ensure_processed_structure()

    epochs = epochs or min(40, AUTODRIVE_CONFIG.get("epochs", 100))
    batch_size = batch_size or AUTODRIVE_CONFIG.get("batch_size", 16)
    image_size = image_size or AUTODRIVE_CONFIG.get("image_size", 640)
    workers = workers or AUTODRIVE_CONFIG.get("num_workers", 8)

    weights_name = f"yolov8{model_size}.pt"
    data_yaml = AUTODRIVE_CONFIG["yolo_data_yaml"]
    run_name = datetime.now().strftime(f"yolov8{model_size}_%Y%m%d_%H%M%S")

    device_arg = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(weights_name)
    results = model.train(
        data=data_yaml,
        imgsz=image_size,
        epochs=epochs,
        batch=batch_size,
        project=Path(AUTODRIVE_CONFIG["model_dir"]) / "runs" / project_name,
        name=run_name,
        exist_ok=True,
        device=device_arg,
        workers=workers,
    )

    best_weight_path = Path(model.trainer.best)
    target_weight = Path(AUTODRIVE_CONFIG["saved_model_path"])
    target_weight.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weight_path, target_weight)

    metrics = _parse_training_metrics(Path(model.trainer.save_dir), getattr(model.trainer, "metrics", None))

    _sync_training_artifacts(Path(model.trainer.save_dir), summary_metrics=metrics)

    summary = {
        "model": f"YOLOv8-{model_size}",
        "epochs": epochs,
        "batch_size": batch_size,
        "image_size": image_size,
        "save_dir": str(model.trainer.save_dir),
        "best_weight": str(target_weight),
        "metrics": metrics,
    }

    existing = load_autodrive_training_results()
    best_model = existing.get("best_model", {})
    best_map = best_model.get("metrics", {}).get("mAP50", 0) or 0
    latest_map = metrics.get("mAP50", 0) or 0
    if latest_map >= best_map:
        best_model = summary

    save_autodrive_training_results({"latest_run": summary, "best_model": best_model})
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train YOLOv8 for KITTI autodrive scene.")
    parser.add_argument("--model_size", default="n", help="YOLOv8 size: n/s/m/l/x")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--image_size", type=int, default=None, help="Input image size")
    parser.add_argument("--workers", type=int, default=None, help="Number of dataloader workers")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    summary = train_yolov8(
        model_size=args.model_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _parse_training_metrics(save_dir: Path, trainer_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Optional[float]]:
    """
    解析 Ultralytics 输出的 results.csv / results.json，提取训练指标。
    """

    trainer_metrics = trainer_metrics or {}

    def _try_aliases(row: Dict[str, Any], aliases: tuple[str, ...]) -> Optional[float]:
        for key in aliases:
            if key in row:
                value = row.get(key)
                if value in (None, ""):
                    continue
                try:
                    return round(float(value), 4)
                except (TypeError, ValueError):
                    continue
        return None

    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        best_row: Dict[str, Any] | None = None
        best_map = -1.0
        with results_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    current_map = float(row.get("metrics/mAP50(B)", row.get("metrics/mAP50", 0)) or 0)
                except (TypeError, ValueError):
                    current_map = 0.0
                if current_map >= best_map:
                    best_map = current_map
                    best_row = row

        if best_row:
            metrics_from_csv = {
                "precision": _try_aliases(best_row, ("metrics/precision(B)", "metrics/precision")),
                "recall": _try_aliases(best_row, ("metrics/recall(B)", "metrics/recall")),
                "mAP50": _try_aliases(best_row, ("metrics/mAP50(B)", "metrics/mAP50")),
                "mAP50-95": _try_aliases(best_row, ("metrics/mAP50-95(B)", "metrics/mAP50-95")),
                "box_loss": _try_aliases(best_row, ("val/box_loss", "train/box_loss")),
                "cls_loss": _try_aliases(best_row, ("val/cls_loss", "train/cls_loss")),
                "obj_loss": _try_aliases(best_row, ("val/dfl_loss", "train/dfl_loss")),
            }
            if any(value is not None for value in metrics_from_csv.values()):
                return metrics_from_csv

    results_json = save_dir / "results.json"
    if results_json.exists():
        try:
            with results_json.open("r", encoding="utf-8") as f:
                raw = json.load(f)
        except json.JSONDecodeError:
            return {}

        def _try_json(keys: tuple[str, ...]) -> Optional[float]:
            for key in keys:
                if key in raw and raw[key] not in (None, ""):
                    try:
                        return round(float(raw[key]), 4)
                    except (TypeError, ValueError):
                        continue
            return None

        metrics_from_json = {
            "precision": _try_json(("metrics/precision(B)", "metrics/precision")),
            "recall": _try_json(("metrics/recall(B)", "metrics/recall")),
            "mAP50": _try_json(("metrics/mAP50(B)", "metrics/mAP50")),
            "mAP50-95": _try_json(("metrics/mAP50-95(B)", "metrics/mAP50-95")),
            "box_loss": _try_json(("val/box_loss", "train/box_loss")),
            "cls_loss": _try_json(("val/cls_loss", "train/cls_loss")),
            "obj_loss": _try_json(("val/dfl_loss", "train/dfl_loss")),
        }
        if any(value is not None for value in metrics_from_json.values()):
            return metrics_from_json

    if trainer_metrics:
        metrics_from_trainer = {
            "precision": _try_aliases(trainer_metrics, ("metrics/precision(B)", "metrics/precision")),
            "recall": _try_aliases(trainer_metrics, ("metrics/recall(B)", "metrics/recall")),
            "mAP50": _try_aliases(trainer_metrics, ("metrics/mAP50(B)", "metrics/mAP50")),
            "mAP50-95": _try_aliases(trainer_metrics, ("metrics/mAP50-95(B)", "metrics/mAP50-95")),
            "box_loss": _try_aliases(trainer_metrics, ("val/box_loss", "train/box_loss")),
            "cls_loss": _try_aliases(trainer_metrics, ("val/cls_loss", "train/cls_loss")),
            "obj_loss": _try_aliases(trainer_metrics, ("val/dfl_loss", "train/dfl_loss")),
        }
        if any(value is not None for value in metrics_from_trainer.values()):
            return metrics_from_trainer

    return {}


def _sync_training_artifacts(save_dir: Path, summary_metrics: Optional[Dict[str, Any]] = None) -> None:
    """同步训练图像与指标到 models/autodrive/training_plots 目录。"""
    plots_dir = Path(AUTODRIVE_CONFIG["training_plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_mapping = {
        "results.png": "训练损失与mAP曲线.png",
        "BoxPR_curve.png": "目标框精准率召回率曲线.png",
        "confusion_matrix_normalized.png": "归一化混淆矩阵.png",
    }

    for src_name, target_name in plot_mapping.items():
        src_path = save_dir / src_name
        if src_path.exists():
            shutil.copy2(src_path, plots_dir / target_name)

    # 将指标信息写入一个 JSON 方便 UI 或排查
    if summary_metrics:
        metrics_path = plots_dir / "latest_metrics.json"
        try:
            metrics_payload = {
                "metrics": summary_metrics,
                "updated_at": datetime.now().isoformat(),
                "source": str(save_dir),
            }
            metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

