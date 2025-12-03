"""时尚服饰分类预测器"""

import io
import os
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

from src.config import FASHION_CONFIG
from src.database import UnifiedDatabase


class FashionPredictor:
    def __init__(self):
        self.model = None
        self.db = UnifiedDatabase()

    def _get_class_name(self, idx):
        cn_name = FASHION_CONFIG['class_names'][idx]
        en_name = FASHION_CONFIG['classes'][idx]
        return en_name, cn_name

    def load_model(self):
        """延迟加载已训练模型"""
        saved_models_dir = os.path.join(FASHION_CONFIG['model_dir'], 'saved_models')
        best_model_path = os.path.join(saved_models_dir, 'best_model.keras')

        search_priority = [
            best_model_path,
            os.path.join(saved_models_dir, 'efficientnetv2b0_finetune_model.keras'),
            os.path.join(saved_models_dir, 'mobilenetv2_transfer_model.keras'),
            os.path.join(saved_models_dir, 'densenet121_transfer_model.keras'),
        ]

        for path in search_priority:
            if path and os.path.exists(path):
                self.model = tf.keras.models.load_model(path)
                try:
                    print(f"已加载时尚服饰模型: {path}")
                except UnicodeEncodeError:
                    print(f"Fashion model loaded: {path}")
                return True

        try:
            print("未找到可用的时尚服饰模型，请先完成训练")
        except UnicodeEncodeError:
            print("No available fashion model found, please train first")
        self.model = None
        return False

    def _preprocess_image(self, image) -> Tuple[Optional[np.ndarray], Optional[Image.Image]]:
        """用于推理的图像预处理（支持灰度图像）"""
        try:
            if isinstance(image, bytes):
                img = Image.open(io.BytesIO(image))
            elif isinstance(image, Image.Image):
                img = image
            else:
                img = Image.open(image)

            # 如果是灰度图，转换为RGB（保持灰度特征，但适配3通道模型输入）
            if img.mode == 'L':
                # 灰度图：转换为RGB（三个通道值相同）
                img = img.convert('RGB')
            elif img.mode != 'RGB':
                # 其他模式（如RGBA）也转换为RGB
                img = img.convert('RGB')
            
            # 调整大小到目标尺寸
            img = img.resize(FASHION_CONFIG['image_size'])
            
            # 转换为numpy数组并归一化
            arr = np.array(img).astype('float32') / 255.0
            arr = np.expand_dims(arr, axis=0)
            return arr, img
        except Exception as exc:
            try:
                print(f"图像预处理失败: {exc}")
            except UnicodeEncodeError:
                print(f"Image preprocessing failed: {exc}")
            return None, None

    def predict(self, image):
        if self.model is None and not self.load_model():
            return None
        arr, original_img = self._preprocess_image(image)
        if arr is None:
            return None
        preds = self.model.predict(arr, verbose=0)[0]
        idx = int(np.argmax(preds))
        en_name, cn_name = self._get_class_name(idx)
        return {
            'class_en': en_name,
            'class_cn': cn_name,
            'confidence': float(preds[idx]),
            'probabilities': preds,
            'original_image': original_img,
        }

    def predict_and_save(self, image_bytes, filename="fashion.jpg"):
        result = self.predict(image_bytes)
        if not result:
            return None

        # 保存到数据库
        buffered = io.BytesIO()
        result['original_image'].save(buffered, format='PNG')
        image_data = buffered.getvalue()
        self.db.save_fashion_prediction(filename, image_data, result['class_cn'], result['confidence'])

        payload = {
            'class': result['class_cn'],
            'class_en': result['class_en'],
            'confidence': result['confidence'],
            'all_probabilities': {
                FASHION_CONFIG['class_names'][i]: float(prob)
                for i, prob in enumerate(result['probabilities'])
            },
        }
        return payload


fashion_predictor = FashionPredictor()

