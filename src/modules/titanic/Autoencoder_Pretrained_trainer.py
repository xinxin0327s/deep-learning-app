import os
import sys
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from model_base import BaseTitanicTrainer


class AutoencoderPretrainedTrainer(BaseTitanicTrainer):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim
        self.model_name = "Autoencoder_Pretrained"

    def build_model(self):
        """简化的变分自编码器"""
        # 编码器
        encoder_inputs = layers.Input(shape=(self.input_dim,))
        x = layers.Dense(32, activation='relu')(encoder_inputs)
        x = layers.BatchNormalization()(x)
        encoded = layers.Dense(16, activation='relu')(x)

        # 解码器
        x = layers.Dense(32, activation='relu')(encoded)
        x = layers.BatchNormalization()(x)
        decoded = layers.Dense(self.input_dim, activation='sigmoid')(x)

        # 自编码器
        autoencoder = models.Model(encoder_inputs, decoded)
        encoder = models.Model(encoder_inputs, encoded)

        # 分类器
        classifier_inputs = layers.Input(shape=(self.input_dim,))
        features = encoder(classifier_inputs)

        x = layers.Dense(24, activation='relu')(features)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(12, activation='relu')(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)

        model = models.Model(classifier_inputs, outputs)

        # 预训练自编码器
        autoencoder.compile(optimizer='adam', loss='mse')

        # 冻结编码器
        for layer in encoder.layers:
            layer.trainable = False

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


def train_autoencoder_pretrained(X_train, y_train, X_val, y_val, X_test, y_test, epochs=100):
    """训练自编码器预训练模型"""
    input_dim = X_train.shape[1]
    trainer = AutoencoderPretrainedTrainer(input_dim)
    return trainer.train(X_train, y_train, X_val, y_val, X_test, y_test, epochs)