import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from src.config import FLOWER_CONFIG
from .data_loader import load_flower_data
from .model_base import BaseModelTrainer


class VGG16Trainer(BaseModelTrainer):
    def __init__(self):
        super().__init__()

    def create_model(self):
        """创建VGG16迁移学习模型"""
        print("🔄 创建VGG16迁移学习模型...")

        # 加载VGG16基础模型
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )

        # 冻结所有基础层
        base_model.trainable = False

        # 构建模型
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dropout(0.5),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dropout(0.2),
            Dense(len(FLOWER_CONFIG['classes']), activation='softmax')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        print("✅ VGG16迁移学习模型创建完成")
        return model

    def train(self, force_retrain=False):
        """训练VGG16模型"""
        print("🚀 开始训练VGG16迁移学习模型...")

        # 检查模型是否已经训练完成
        if not force_retrain and self.check_model_trained('VGG16_Transfer'):
            if self.load_existing_model_info('VGG16_Transfer'):
                return self.model_info.get('VGG16_Transfer')

        # 加载数据
        train_gen, val_gen, test_gen = load_flower_data()

        # 创建模型
        model = self.create_model()

        print(f"📐 VGG16_Transfer 参数数量: {model.count_params():,}")

        # 计算可训练参数
        trainable_count = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
        non_trainable_count = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])

        print(f"🔧 可训练参数: {trainable_count:,}")
        print(f"🔒 不可训练参数: {non_trainable_count:,}")

        # 训练模型
        model_info = self.train_model(model, 'VGG16_Transfer', train_gen, val_gen, test_gen)
        self.model_info['VGG16_Transfer'] = model_info

        return model_info


def train_vgg16(force_retrain=False):
    """训练VGG16模型（兼容接口）"""
    trainer = VGG16Trainer()
    return trainer.train(force_retrain=force_retrain)


if __name__ == "__main__":
    train_vgg16()