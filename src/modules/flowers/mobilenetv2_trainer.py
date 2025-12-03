import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from src.config import FLOWER_CONFIG
from .data_loader import load_flower_data
from .model_base import BaseModelTrainer


class MobileNetV2Trainer(BaseModelTrainer):
    def __init__(self):
        super().__init__()

    def create_model(self):
        """创建MobileNetV2迁移学习模型 - 冻结所有层但保持MobileNet特色"""
        print("🔄 创建MobileNetV2迁移学习模型...")

        # 加载MobileNetV2基础模型
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )

        # 冻结所有基础层 - 统一策略
        base_model.trainable = False

        # 构建模型 - MobileNetV2特色：轻量级网络使用更紧凑的分类头
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dropout(0.3),  # 更少的dropout，利用MobileNet的高效特征
            Dense(128, activation='relu'),  # 更少的神经元，匹配MobileNet的轻量特性
            BatchNormalization(),
            Dropout(0.2),
            Dense(len(FLOWER_CONFIG['classes']), activation='softmax')
            # 更少的层数，保持轻量特色
        ])

        # 使用相同的优化器配置保证公平对比
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        print("✅ MobileNetV2迁移学习模型创建完成（冻结所有层+MobileNet特色结构）")
        return model

    def train(self, force_retrain=False):
        """训练MobileNetV2模型"""
        print("🚀 开始训练MobileNetV2迁移学习模型...")

        # 检查模型是否已经训练完成
        if not force_retrain and self.check_model_trained('MobileNetV2_Finetune'):
            if self.load_existing_model_info('MobileNetV2_Finetune'):
                return self.model_info.get('MobileNetV2_Finetune')

        # 加载数据
        train_gen, val_gen, test_gen = load_flower_data()

        # 创建模型
        model = self.create_model()

        print(f"📐 MobileNetV2_Finetune 参数数量: {model.count_params():,}")

        # 计算可训练参数
        trainable_count = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
        non_trainable_count = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])

        print(f"🔧 可训练参数: {trainable_count:,}")
        print(f"🔒 不可训练参数: {non_trainable_count:,}")

        # 训练模型
        model_info = self.train_model(model, 'MobileNetV2_Finetune', train_gen, val_gen, test_gen)
        self.model_info['MobileNetV2_Finetune'] = model_info

        return model_info


def train_mobilenetv2(force_retrain=False):
    """训练MobileNetV2模型（兼容接口）"""
    trainer = MobileNetV2Trainer()
    return trainer.train(force_retrain=force_retrain)


if __name__ == "__main__":
    train_mobilenetv2()