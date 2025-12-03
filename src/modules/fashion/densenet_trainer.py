"""DenseNet121 迁移学习训练器"""

import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.layers import (
    BatchNormalization,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Lambda,
    Rescaling,
)

from src.config import FASHION_CONFIG
from .data_loader import load_fashion_data
from .model_base import FashionBaseTrainer


class DenseNet121Trainer(FashionBaseTrainer):
    model_name = 'DenseNet121_Transfer'

    def create_model(self):
        inputs = tf.keras.Input(shape=(*FASHION_CONFIG['image_size'], 3))
        x = Rescaling(255.0, name='rescale_to_255')(inputs)
        x = Lambda(preprocess_input, name='densenet_preprocess')(x)

        backbone = DenseNet121(include_top=False, weights='imagenet')
        backbone.trainable = False

        x = backbone(x, training=False)
        x = GlobalAveragePooling2D()(x)
        x = BatchNormalization()(x)
        x = Dropout(0.45)(x)
        x = Dense(224, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        outputs = Dense(FASHION_CONFIG['num_classes'], activation='softmax')(x)

        model = tf.keras.Model(inputs, outputs, name=self.model_name)
        return self.compile_model(model, learning_rate=5e-4)

    def train(self, force_retrain=False):
        if not force_retrain and self.check_model_trained(self.model_name):
            if self.load_existing_model_info(self.model_name):
                return self.model_info[self.model_name]

        train_ds, val_ds, test_ds = load_fashion_data()
        model = self.create_model()
        return self.train_model(model, self.model_name, train_ds, val_ds, test_ds)


def train_densenet121(force_retrain=False):
    trainer = DenseNet121Trainer()
    return trainer.train(force_retrain=force_retrain)


if __name__ == "__main__":
    train_densenet121()

