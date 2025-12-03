import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

from src.config import FLOWER_CONFIG
from src.database import FlowerDatabase


class FlowerPredictor:
    def __init__(self):
        self.model = None
        self.db = FlowerDatabase()
        # 延迟加载模型，避免训练时的干扰
        # self.load_model()

    def load_model(self):
        """加载训练好的模型 - 彻底修复版本"""
        try:
            # 修复路径配置
            model_dir = FLOWER_CONFIG['model_dir']
            saved_models_dir = os.path.join(model_dir, 'saved_models')

            # 首先检查最佳模型
            best_model_path = os.path.join(saved_models_dir, 'best_model.keras')

            print(f"🔍 尝试加载最佳模型: {best_model_path}")

            if os.path.exists(best_model_path):
                self.model = tf.keras.models.load_model(best_model_path)
                print(f"✅ 最佳模型加载成功: {best_model_path}")
                return True  # 返回成功状态

            # 如果最佳模型不存在，查找其他模型
            print("💡 最佳模型不存在，查找其他可用模型...")

            if os.path.exists(saved_models_dir):
                model_files = [f for f in os.listdir(saved_models_dir) if f.endswith('.keras')]
                print(f"📂 找到的模型文件: {model_files}")

                if model_files:
                    # 按优先级选择模型
                    preferred_models = [
                        'mobilenetv2_finetune_model.keras',
                        'resnet50_transfer_model.keras',
                        'vgg16_transfer_model.keras'
                    ]

                    for preferred in preferred_models:
                        if preferred in model_files:
                            model_path = os.path.join(saved_models_dir, preferred)
                            self.model = tf.keras.models.load_model(model_path)
                            print(f"✅ 加载模型: {model_path}")
                            return True

                    # 如果没有优先模型，加载第一个找到的
                    first_model = os.path.join(saved_models_dir, model_files[0])
                    self.model = tf.keras.models.load_model(first_model)
                    print(f"✅ 加载第一个可用模型: {first_model}")
                    return True

            print("❌ 未找到任何模型文件，请先训练模型")
            self.model = None
            return False

        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            self.model = None
            return False

    def preprocess_image(self, image):
        """预处理图像"""
        try:
            if isinstance(image, str):
                image = Image.open(image)
            elif isinstance(image, bytes):
                image = Image.open(io.BytesIO(image))

            image = image.resize(FLOWER_CONFIG['image_size'])
            image = image.convert('RGB')

            img_array = np.array(image) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            return img_array, image
        except Exception as e:
            print(f"❌ 图像预处理错误: {e}")
            return None, None

    def predict(self, image):
        """预测图像类别"""
        # 按需加载模型
        if self.model is None:
            self.load_model()

        if self.model is None:
            print("❌ 模型未加载")
            return None, None, None

        try:
            img_array, original_image = self.preprocess_image(image)
            if img_array is None:
                return None, None, None

            predictions = self.model.predict(img_array, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = np.max(predictions[0])

            predicted_class = FLOWER_CONFIG['classes'][predicted_class_idx]

            print(f"🔍 预测结果: {predicted_class}, 置信度: {confidence:.4f}")
            return predicted_class, confidence, predictions[0]
        except Exception as e:
            print(f"❌ 预测错误: {e}")
            return None, None, None

    def predict_and_save(self, image, filename="unknown.jpg"):
        """预测并保存结果到数据库"""
        predicted_class, confidence, all_probs = self.predict(image)

        if predicted_class is not None:
            img_byte_arr = io.BytesIO()
            if isinstance(image, Image.Image):
                image.save(img_byte_arr, format='JPEG')
            else:
                if isinstance(image, str):
                    img = Image.open(image)
                else:
                    img = Image.open(io.BytesIO(image))
                img.save(img_byte_arr, format='JPEG')

            image_data = img_byte_arr.getvalue()

            self.db.save_prediction(filename, image_data, predicted_class, confidence)

            return {
                'class': predicted_class,
                'confidence': confidence,
                'all_probabilities': dict(zip(FLOWER_CONFIG['classes'], all_probs.tolist()))
            }

        return None


# 创建全局预测器实例（但不立即加载模型）
flower_predictor = FlowerPredictor()

if __name__ == "__main__":
    print("🔍 测试花卉预测器...")
    predictor = FlowerPredictor()
    predictor.load_model()  # 显式加载
    if predictor.model is not None:
        print("✅ 花卉预测器初始化成功")
    else:
        print("❌ 花卉预测器初始化失败")