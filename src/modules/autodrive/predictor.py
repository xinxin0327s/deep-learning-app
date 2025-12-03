"""
自动驾驶 YOLO 推理占位实现
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import io
from typing import Any, Dict, List, Optional

from PIL import Image
from ultralytics import YOLO  # type: ignore

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import AUTODRIVE_CONFIG


class AutodrivePredictor:
    """
    负责加载 YOLO 模型并提供统一推理接口。
    目前为占位实现，后续完成模型训练后填充真实逻辑。
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = Path(model_path or AUTODRIVE_CONFIG["saved_model_path"])
        self.model = None

    def load_model(self) -> bool:
        """
        加载 YOLO 模型。
        TODO: 使用 ultralytics.YOLO 或其它推理库替换占位逻辑。
        """
        if not self.model_path.exists():
            return False

        if self.model is None:
            self.model = YOLO(str(self.model_path))

        return True

    def predict(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        对单张图像进行检测，返回目标列表与可视化图片。
        """
        if self.model is None:
            raise RuntimeError("模型尚未加载，调用 load_model() 后再试。")

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        results = self.model.predict(image, verbose=False)
        if not results:
            return {"detections": [], "preview": image}

        result = results[0]
        detections: List[Dict[str, Any]] = []
        names = self.model.names  # type: ignore[attr-defined]

        for box in result.boxes:
            cls_id = int(box.cls.item())
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            detections.append(
                {
                    "label": label,
                    "confidence": round(float(box.conf.item()), 4),
                    "bbox": [round(float(v), 4) for v in box.xyxy[0].tolist()],
                }
            )

        plotted = result.plot()  # BGR numpy array
        preview = Image.fromarray(plotted[..., ::-1])

        return {"detections": detections, "preview": preview}


autodrive_predictor = AutodrivePredictor()

