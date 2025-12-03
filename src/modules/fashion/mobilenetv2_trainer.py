"""MobileNetV2 迁移学习训练器"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, GlobalAveragePooling2D

from src.config import FASHION_CONFIG
from .data_loader import load_fashion_data
from .model_base import FashionBaseTrainer


class MobileNetV2Trainer(FashionBaseTrainer):
    model_name = 'MobileNetV2_Transfer'

    def create_model(self):
        inputs = tf.keras.Input(shape=(*FASHION_CONFIG['image_size'], 3))
        backbone = MobileNetV2(include_top=False, weights='imagenet', input_tensor=inputs, alpha=1.0)
        backbone.trainable = False

        x = backbone.output
        x = GlobalAveragePooling2D()(x)
        x = BatchNormalization()(x)
        x = Dropout(0.35)(x)
        x = Dense(192, activation='relu')(x)
        x = Dropout(0.25)(x)
        outputs = Dense(FASHION_CONFIG['num_classes'], activation='softmax')(x)

        model = tf.keras.Model(inputs, outputs, name=self.model_name)
        return self.compile_model(model, learning_rate=8e-4)

    def train(self, force_retrain=False):
        if not force_retrain and self.check_model_trained(self.model_name):
            if self.load_existing_model_info(self.model_name):
                return self.model_info[self.model_name]

        train_ds, val_ds, test_ds = load_fashion_data()
        model = self.create_model()
        return self.train_model(model, self.model_name, train_ds, val_ds, test_ds)


def train_mobilenetv2(force_retrain=False):
    trainer = MobileNetV2Trainer()
    return trainer.train(force_retrain=force_retrain)


if __name__ == "__main__":
    train_mobilenetv2()

