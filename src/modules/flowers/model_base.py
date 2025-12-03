import os
import matplotlib.pyplot as plt
import numpy as np
import json

# 设置Matplotlib的字体，使其支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from src.config import FLOWER_CONFIG
from .data_loader import load_flower_data
from .training_utils import check_training_status, get_training_results, update_training_results


class BaseModelTrainer:
    def __init__(self):
        self.history = None
        self.model_info = {}
        # 创建模型目录
        self.create_model_dirs()

    def create_model_dirs(self):
        """创建模型保存目录 - 修复版本"""
        model_dir = FLOWER_CONFIG['model_dir']
        saved_models_dir = os.path.join(model_dir, 'saved_models')
        training_plots_dir = os.path.join(model_dir, 'training_plots')

        # 检查并创建目录，避免重复"创建"消息
        saved_created = not os.path.exists(saved_models_dir)
        plots_created = not os.path.exists(training_plots_dir)

        os.makedirs(saved_models_dir, exist_ok=True)
        os.makedirs(training_plots_dir, exist_ok=True)

        if saved_created:
            print(f"✅ 创建模型目录: {saved_models_dir}")
        else:
            print(f"📁 使用现有模型目录: {saved_models_dir}")

        if plots_created:
            print(f"✅ 创建训练曲线目录: {training_plots_dir}")
        else:
            print(f"📁 使用现有训练曲线目录: {training_plots_dir}")

    def plot_training_history(self, history, model_name):
        """绘制训练曲线"""
        plt.figure(figsize=(12, 5))

        # 准确率曲线
        plt.subplot(1, 2, 1)
        if 'accuracy' in history.history:
            plt.plot(history.history['accuracy'], label='训练准确率', linewidth=2, color='#1f77b4')
        if 'val_accuracy' in history.history:
            plt.plot(history.history['val_accuracy'], label='验证准确率', linewidth=2, color='#ff7f0e')
        plt.title(f'{model_name} - 准确率曲线', fontsize=12, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim(0.3, 1.0)

        # 损失曲线
        plt.subplot(1, 2, 2)
        if 'loss' in history.history:
            plt.plot(history.history['loss'], label='训练损失', linewidth=2, color='#1f77b4')
        if 'val_loss' in history.history:
            plt.plot(history.history['val_loss'], label='验证损失', linewidth=2, color='#ff7f0e')
        plt.title(f'{model_name} - 损失曲线', fontsize=12, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 保存图像
        plots_dir = os.path.join(FLOWER_CONFIG['model_dir'], 'training_plots')
        plot_path = os.path.join(plots_dir, f'{model_name}_training.png')
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

        return plot_path

    def get_callbacks(self, model_name):
        """获取回调函数列表"""
        saved_models_dir = os.path.join(FLOWER_CONFIG['model_dir'], 'saved_models')
        model_save_path = os.path.join(saved_models_dir, f'{model_name.lower()}_model.keras')

        # 模型检查点
        checkpoint = ModelCheckpoint(
            model_save_path,
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        )

        # 早停机制
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1,
            min_delta=0.001
        )

        # 学习率调度
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )

        return [checkpoint, early_stopping, reduce_lr]

    def check_model_trained(self, model_name):
        """检查模型是否已经训练完成"""
        try:
            # 检查训练状态
            training_status = check_training_status()

            if model_name in training_status:
                status = training_status[model_name]

                if status['fully_trained']:
                    print(f"✅ {model_name} 已经训练完成，跳过训练")
                    return True
                else:
                    print(f"🔄 {model_name} 未完全训练，需要训练")
                    if not status['model_exists']:
                        print(f"   ❌ 模型文件不存在")
                    if not status['plot_exists']:
                        print(f"   ❌ 训练曲线不存在")
                    return False
            else:
                print(f"❌ {model_name} 不在训练状态检查中")
                return False

        except Exception as e:
            print(f"⚠️ 检查模型状态时出错: {e}")
            import traceback
            traceback.print_exc()
            return False

    def train_model(self, model, model_name, train_gen, val_gen, test_gen):
        """训练单个模型"""
        print(f"🎯 开始训练{model_name}...")

        # 获取回调函数
        callbacks = self.get_callbacks(model_name)

        # 统一使用25个epochs
        epochs = 25

        # 训练模型
        history = model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )

        # 绘制训练曲线
        plot_path = self.plot_training_history(history, model_name)

        # 评估模型 - 使用独立的测试集
        test_loss, test_accuracy = model.evaluate(test_gen, verbose=0)

        # 保存模型信息到训练结果
        model_data = {
            'test_accuracy': float(test_accuracy),
            'test_loss': float(test_loss),
            'model_path': callbacks[0].filepath,
            'plot_path': plot_path,
            'parameters': model.count_params()
        }

        # 更新训练结果
        update_training_results(model_name, model_data)

        # 保存到当前实例
        model_info = {
            'name': model_name,
            'model': model,
            'history': history,
            'test_accuracy': test_accuracy,
            'test_loss': test_loss,
            'plot_path': plot_path,
            'model_path': callbacks[0].filepath,
            'parameters': model.count_params()
        }

        print(f"✅ {model_name}训练完成！")
        val_accuracy = history.history['val_accuracy'][-1] if 'val_accuracy' in history.history else 0.0
        print(f"   📊 验证准确率: {val_accuracy:.4f}")
        print(f"   🎯 测试准确率: {test_accuracy:.4f}")

        return model_info

    def load_existing_model_info(self, model_name):
        """加载已训练模型的详细信息"""
        try:
            # 获取训练结果
            results = get_training_results()

            if model_name in results and results[model_name].get('test_accuracy') is not None:
                model_data = results[model_name]

                # 检查模型文件是否存在
                if not os.path.exists(model_data['model_path']):
                    print(f"❌ 模型文件不存在: {model_data['model_path']}")
                    return False

                # 加载模型
                model = tf.keras.models.load_model(model_data['model_path'])

                # 构建模型信息
                self.model_info[model_name] = {
                    'name': model_name,
                    'model': model,
                    'history': None,
                    'test_accuracy': model_data['test_accuracy'],
                    'test_loss': model_data['test_loss'],
                    'plot_path': model_data['plot_path'],
                    'model_path': model_data['model_path'],
                    'parameters': model_data['parameters']
                }

                print(f"✅ 已加载 {model_name} 的预训练结果")
                print(f"   📊 测试准确率: {model_data['test_accuracy']:.4f}")
                return True
            else:
                print(f"❌ {model_name} 在训练结果中没有完整数据")
                return False

        except Exception as e:
            print(f"❌ 加载 {model_name} 预训练结果失败: {e}")
            return False