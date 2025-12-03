import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from src.config import FLOWER_CONFIG
from .data_loader import load_flower_data
from .model_base import BaseModelTrainer


class ResNet50Trainer(BaseModelTrainer):
    def __init__(self):
        super().__init__()

    def create_model(self):
        """创建ResNet50迁移学习模型 - 冻结所有层但保持ResNet特色"""
        print("🔄 创建ResNet50迁移学习模型...")

        # 加载ResNet50基础模型
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )

        # 冻结所有基础层 - 统一策略
        base_model.trainable = False

        # 构建模型 - ResNet50特色：更深的网络使用更复杂的分类头
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dropout(0.4),  # 稍少的dropout，利用ResNet的强特征提取能力
            Dense(512, activation='relu'),  # 更多的神经元，匹配ResNet的深度
            BatchNormalization(),
            Dropout(0.3),
            Dense(256, activation='relu'),  # 保持深度结构
            Dropout(0.2),
            Dense(len(FLOWER_CONFIG['classes']), activation='softmax')
        ])

        # 使用相同的优化器配置保证公平对比
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        print("✅ ResNet50迁移学习模型创建完成（冻结所有层+ResNet特色结构）")
        return model

    def train(self, force_retrain=False):
        """训练ResNet50模型"""
        print("🚀 开始训练ResNet50迁移学习模型...")

        # 检查模型是否已经训练完成
        if not force_retrain and self.check_model_trained('ResNet50_Transfer'):
            if self.load_existing_model_info('ResNet50_Transfer'):
                return self.model_info.get('ResNet50_Transfer')

        # 加载数据
        train_gen, val_gen, test_gen = load_flower_data()

        # 创建模型
        model = self.create_model()

        print(f"📐 ResNet50_Transfer 参数数量: {model.count_params():,}")

        # 计算可训练参数
        trainable_count = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
        non_trainable_count = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])

        print(f"🔧 可训练参数: {trainable_count:,}")
        print(f"🔒 不可训练参数: {non_trainable_count:,}")

        # 训练模型
        model_info = self.train_model(model, 'ResNet50_Transfer', train_gen, val_gen, test_gen)
        self.model_info['ResNet50_Transfer'] = model_info

        return model_info


def train_resnet50(force_retrain=False):
    """训练ResNet50模型（兼容接口）"""
    trainer = ResNet50Trainer()
    return trainer.train(force_retrain=force_retrain)


if __name__ == "__main__":
    train_resnet50()