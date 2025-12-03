"""
场景5：自动驾驶目标检测模块入口
"""

from .autodrive_ui import show_autodrive_interface
from .label_converter import convert_kitti_to_yolo
from .predictor import AutodrivePredictor
from .yolo_trainer import train_yolov8

__all__ = [
    "show_autodrive_interface",
    "convert_kitti_to_yolo",
    "AutodrivePredictor",
    "train_yolov8",
]

