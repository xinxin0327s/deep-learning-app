"""时尚服饰分类训练基类"""

import os
import json
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.config import FASHION_CONFIG
from .data_loader import load_fashion_data, get_dataset_statistics
from .training_utils import (
    ensure_fashion_directories,
    check_fashion_training_status,
    get_fashion_training_results,
    update_fashion_training_results,
)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class FashionBaseTrainer:
    def __init__(self):
        ensure_fashion_directories()
        self.model_info = {}
        self.history = None

    def get_callbacks(self, model_name):
        """定义统一的回调策略"""
        saved_models_dir = os.path.join(FASHION_CONFIG['model_dir'], 'saved_models')
        model_path = os.path.join(saved_models_dir, f'{model_name.lower()}_model.keras')

        checkpoint = ModelCheckpoint(
            model_path,
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1,
        )
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True,
            verbose=1,
        )
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            patience=4,
            factor=0.3,
            min_lr=1e-6,
            verbose=1,
        )
        return [checkpoint, early_stopping, reduce_lr]

    def plot_history(self, history, model_name):
        """绘制训练曲线"""
        plots_dir = os.path.join(FASHION_CONFIG['model_dir'], 'training_plots')
        os.makedirs(plots_dir, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(history.history.get('accuracy', []), label='训练')
        axes[0].plot(history.history.get('val_accuracy', []), label='验证')
        axes[0].set_title('准确率')
        axes[0].legend()
        axes[0].set_ylim(0.5, 1.05)

        axes[1].plot(history.history.get('loss', []), label='训练')
        axes[1].plot(history.history.get('val_loss', []), label='验证')
        axes[1].set_title('损失')
        axes[1].legend()

        fig.suptitle(f"{model_name} 训练过程", fontsize=14)
        plot_path = os.path.join(plots_dir, f'{model_name}_training.png')
        fig.tight_layout()
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)
        return plot_path

    def check_model_trained(self, model_name):
        """检测模型是否已经完整训练"""
        status = check_fashion_training_status()
        info = status.get(model_name, {})
        return info.get('fully_trained', False)

    def load_existing_model_info(self, model_name):
        """如果已有训练结果则直接加载"""
        results = get_fashion_training_results()
        model_result = results.get(model_name)
        if not model_result or 'model_path' not in model_result:
            return False
        model_path = model_result['model_path']
        if not os.path.exists(model_path):
            return False
        model = tf.keras.models.load_model(model_path)
        self.model_info[model_name] = {
            'name': model_name,
            'model': model,
            'test_accuracy': model_result.get('test_accuracy'),
            'test_loss': model_result.get('test_loss'),
            'plot_path': model_result.get('plot_path'),
            'parameters': model_result.get('parameters'),
            'model_path': model_path,
        }
        return True

    def train_model(self, model, model_name, train_ds, val_ds, test_ds):
        """统一的训练流程"""
        callbacks = self.get_callbacks(model_name)
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=FASHION_CONFIG['epochs'],
            callbacks=callbacks,
            verbose=1,
        )
        plot_path = self.plot_history(history, model_name)
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)
        model_info = {
            'name': model_name,
            'test_accuracy': float(test_acc),
            'test_loss': float(test_loss),
            'plot_path': plot_path,
            'parameters': model.count_params(),
            'model_path': callbacks[0].filepath,
            'data_stats': get_dataset_statistics(),
        }
        update_fashion_training_results(model_name, model_info)
        self.model_info[model_name] = model_info
        return model_info

    def compile_model(self, model, learning_rate=1e-3):
        """统一的编译策略"""
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
            metrics=['accuracy'],
        )
        return model

