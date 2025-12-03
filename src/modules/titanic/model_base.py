import os
import matplotlib.pyplot as plt
import numpy as np
import json
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from src.config import TITANIC_CONFIG

# 设置Matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class BaseTitanicTrainer:
    def __init__(self):
        self.history = None
        self.model_info = {}
        # 确保目录存在
        self.ensure_directories()

    def ensure_directories(self):
        """确保所需目录存在"""
        directories = [
            TITANIC_CONFIG['model_dir'],
            os.path.join(TITANIC_CONFIG['model_dir'], 'saved_models'),
            os.path.join(TITANIC_CONFIG['model_dir'], 'training_plots')
        ]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"✅ 确保目录存在: {directory}")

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
        plt.ylim(0, 1.0)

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
        plots_dir = os.path.join(TITANIC_CONFIG['model_dir'], 'training_plots')
        plot_path = os.path.join(plots_dir, f'{model_name}_training.png')
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

        return plot_path

    def get_callbacks(self, model_name):
        """获取回调函数列表 - 修复版本"""
        saved_models_dir = os.path.join(TITANIC_CONFIG['model_dir'], 'saved_models')

        # 确保保存目录存在
        os.makedirs(saved_models_dir, exist_ok=True)

        model_save_path = os.path.join(saved_models_dir, f'{model_name.lower()}_model.keras')

        # 模型检查点 - 修复保存路径
        checkpoint = ModelCheckpoint(
            filepath=model_save_path,  # 明确指定filepath参数
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False,  # 保存整个模型，而不仅仅是权重
            mode='max',
            verbose=1
        )

        # 学习率调度
        reduce_lr = ReduceLROnPlateau(
            monitor='val_accuracy',  # 监控准确率更直观
            factor=0.5,
            patience=8,  # 合理耐心值
            min_lr=1e-6,
            verbose=1,
            mode='max'
        )

        # 早停机制
        early_stopping = EarlyStopping(
            monitor='val_accuracy',  # 监控准确率
            patience=25,  # 给模型足够时间
            restore_best_weights=True,
            verbose=1,
            mode='max',
            min_delta=0.001
        )

        return [checkpoint, early_stopping, reduce_lr]

    def update_training_results(self, model_name, model_data):
        """更新训练结果到JSON文件"""
        results_path = os.path.join(TITANIC_CONFIG['model_dir'], 'training_results.json')

        # 读取现有结果或创建新文件
        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                results = json.load(f)
        else:
            # 更新为新的模型结构
            results = {
                'Pretrained_MLP': {},
                'Autoencoder_Pretrained': {},
                'Transformer_Pretrained': {},
                'best_model': {},
                'best_by_accuracy': {}
            }

        # 如果结果文件中缺少新模型键，则添加
        required_keys = ['Pretrained_MLP', 'Autoencoder_Pretrained', 'Transformer_Pretrained']
        for key in required_keys:
            if key not in results:
                results[key] = {}

        # 更新模型数据
        if model_name in results:
            results[model_name].update(model_data)

            # 更新最佳模型
            if 'test_accuracy' in model_data:
                current_best = results.get('best_model', {})
                current_best_accuracy = current_best.get('accuracy', 0)

                if model_data['test_accuracy'] > current_best_accuracy:
                    results['best_model'] = {
                        'name': model_name,
                        'accuracy': model_data['test_accuracy']
                    }
                    results['best_by_accuracy'] = {
                        'name': model_name,
                        'accuracy': model_data['test_accuracy']
                    }
                    print(f"🎉 新的最佳模型: {model_name} (准确率: {model_data['test_accuracy']:.4f})")

        # 保存结果
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"✅ 更新 {model_name} 的训练结果")

    def train_model(self, model, model_name, X_train, y_train, X_val, y_val, X_test, y_test):
        """训练单个模型 - 修复版本"""
        print(f"🎯 开始训练{model_name}...")

        # 获取回调函数
        callbacks = self.get_callbacks(model_name)

        # 训练模型
        history = model.fit(
            X_train, y_train,
            epochs=50,
            batch_size=32,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )

        # 绘制训练曲线
        plot_path = self.plot_training_history(history, model_name)

        # 评估模型
        evaluation_results = model.evaluate(X_test, y_test, verbose=0)

        # 正确解包评估结果
        if len(evaluation_results) >= 2:
            test_loss = evaluation_results[0]
            test_accuracy = evaluation_results[1]
        else:
            test_loss = evaluation_results[0]
            test_accuracy = 0.0

        # 手动保存模型（确保模型被保存）
        saved_models_dir = os.path.join(TITANIC_CONFIG['model_dir'], 'saved_models')
        final_model_path = os.path.join(saved_models_dir, f'{model_name.lower()}_model.keras')

        # 确保使用最佳权重保存模型
        model.save(final_model_path)
        print(f"💾 模型已保存: {final_model_path}")

        # 保存模型信息
        model_data = {
            'test_accuracy': float(test_accuracy),
            'test_loss': float(test_loss),
            'model_path': final_model_path,
            'plot_path': plot_path,
            'parameters': model.count_params()
        }

        # 更新训练结果
        self.update_training_results(model_name, model_data)

        # 保存到当前实例
        model_info = {
            'name': model_name,
            'model': model,
            'history': history,
            'test_accuracy': test_accuracy,
            'test_loss': test_loss,
            'plot_path': plot_path,
            'model_path': final_model_path,
            'parameters': model.count_params()
        }

        print(f"✅ {model_name}训练完成！")
        val_accuracy = history.history['val_accuracy'][-1] if 'val_accuracy' in history.history else 0.0
        print(f"   📊 验证准确率: {val_accuracy:.4f}")
        print(f"   🎯 测试准确率: {test_accuracy:.4f}")

        return model_info