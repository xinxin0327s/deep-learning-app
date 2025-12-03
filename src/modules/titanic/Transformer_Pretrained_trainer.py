import os
import sys
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from model_base import BaseTitanicTrainer


class TransformerPretrainedTrainer(BaseTitanicTrainer):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim
        self.model_name = "Transformer_Pretrained"

    def build_model(self):
        """确保所有维度匹配的Transformer风格模型"""
        inputs = layers.Input(shape=(self.input_dim,))

        # 统一使用64维特征，确保所有残差连接维度一致
        x = layers.Dense(64, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x_main = layers.Dropout(0.3)(x)  # 保存主路径

        # 第一残差块 - 输入输出都是64维
        x1 = layers.Dense(32, activation='relu')(x_main)
        x1 = layers.LayerNormalization()(x1)
        x1 = layers.Dropout(0.2)(x1)
        x1 = layers.Dense(64, activation='relu')(x1)  # 确保输出是64维
        x = layers.Add()([x_main, x1])  # 64 + 64 = 64
        x = layers.LayerNormalization()(x)

        # 更新主路径
        x_main = x

        # 第二残差块 - 输入输出都是64维
        x2 = layers.Dense(32, activation='relu')(x_main)
        x2 = layers.LayerNormalization()(x2)
        x2 = layers.Dropout(0.2)(x2)
        x2 = layers.Dense(64, activation='relu')(x2)  # 确保输出是64维
        x = layers.Add()([x_main, x2])  # 64 + 64 = 64
        x = layers.LayerNormalization()(x)

        # 更新主路径
        x_main = x

        # 第三残差块 - 输入输出都是64维
        x3 = layers.Dense(32, activation='relu')(x_main)
        x3 = layers.LayerNormalization()(x3)
        x3 = layers.Dropout(0.2)(x3)
        x3 = layers.Dense(64, activation='relu')(x3)  # 确保输出是64维
        x = layers.Add()([x_main, x3])  # 64 + 64 = 64
        x = layers.LayerNormalization()(x)

        # 分类头 - 逐步降维
        x = layers.Dense(32, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        x = layers.Dense(16, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)

        outputs = layers.Dense(1, activation='sigmoid')(x)

        model = models.Model(inputs=inputs, outputs=outputs)

        optimizer = Adam(learning_rate=0.001)
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train(self, X_train, y_train, X_val, y_val, X_test, y_test, epochs=100):
        """训练模型"""
        print(f"🚀 开始训练 {self.model_name}...")

        if hasattr(X_train, 'values'):
            X_train = X_train.values
            X_val = X_val.values
            X_test = X_test.values
        if hasattr(y_train, 'values'):
            y_train = y_train.values
            y_val = y_val.values
            y_test = y_test.values

        model = self.build_model()
        model_info = self.train_model(model, self.model_name, X_train, y_train, X_val, y_val, X_test, y_test)

        return model_info


def train_transformer_pretrained(X_train, y_train, X_val, y_val, X_test, y_test, epochs=100):
    """训练Transformer预训练模型"""
    input_dim = X_train.shape[1]
    trainer = TransformerPretrainedTrainer(input_dim)
    return trainer.train(X_train, y_train, X_val, y_val, X_test, y_test, epochs)