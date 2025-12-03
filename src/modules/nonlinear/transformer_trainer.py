"""
Transformer 回归模型训练器
使用 Transformer 架构进行非线性系统回归预测
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import json

# 修复导入路径：支持直接运行和作为模块导入
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.config import NONLINEAR_CONFIG
from .data_generator import NonlinearDataGenerator
from .data_loader import NonlinearDataLoader

# 设置Matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class TransformerBlock(layers.Layer):
    """Transformer 编码器块"""
    
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
    
    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "rate": self.rate,
        })
        return config


class TransformerRegressor:
    """Transformer 回归模型"""
    
    def __init__(self, n_inputs, n_outputs, embed_dim=64, num_heads=4, ff_dim=128, num_layers=2):
        """
        初始化 Transformer 回归模型
        
        参数:
            n_inputs: 输入维度
            n_outputs: 输出维度
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            ff_dim: 前馈网络维度
            num_layers: Transformer 层数
        """
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_layers = num_layers
        self.model = None
        
    def build_model(self):
        """构建 Transformer 回归模型"""
        inputs = layers.Input(shape=(self.n_inputs,))
        
        # 将输入扩展为序列（添加位置编码）
        x = layers.Dense(self.embed_dim)(inputs)
        x = layers.Reshape((1, self.embed_dim))(x)
        
        # 添加位置编码
        positions = tf.range(start=0, limit=1, delta=1)
        positions = tf.cast(positions, tf.float32)
        position_embedding = layers.Embedding(1, self.embed_dim)(positions)
        x = x + position_embedding
        
        # Transformer 编码器层
        for _ in range(self.num_layers):
            x = TransformerBlock(self.embed_dim, self.num_heads, self.ff_dim)(x)
        
        # 全局平均池化
        x = layers.GlobalAveragePooling1D()(x)
        
        # 回归头
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.1)(x)
        outputs = layers.Dense(self.n_outputs, activation="linear")(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        self.model = model
        return model
    
    def compile_model(self, learning_rate=0.001):
        """编译模型"""
        if self.model is None:
            self.build_model()
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="mse",
            metrics=["mae", "mse"]
        )
        
        return self.model


class TransformerTrainer:
    """Transformer 模型训练器"""
    
    def __init__(self):
        self.model = None
        self.history = None
        self.model_info = {}
        self.ensure_directories()
        
    def ensure_directories(self):
        """确保目录存在 - 与场景1、2保持一致"""
        model_dir = NONLINEAR_CONFIG['model_dir']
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
    
    def create_model(self, n_inputs, n_outputs):
        """创建 Transformer 模型"""
        print("🔄 创建 Transformer 回归模型...")
        
        regressor = TransformerRegressor(
            n_inputs=n_inputs,
            n_outputs=n_outputs,
            embed_dim=64,
            num_heads=4,
            ff_dim=128,
            num_layers=2
        )
        
        model = regressor.build_model()
        regressor.compile_model(learning_rate=0.001)
        
        print("✅ Transformer 模型创建完成")
        return model
    
    def get_callbacks(self, model_name):
        """获取回调函数"""
        saved_models_dir = os.path.join(NONLINEAR_CONFIG['model_dir'], 'saved_models')
        model_save_path = os.path.join(saved_models_dir, f'{model_name.lower()}_model.keras')
        
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                model_save_path,
                save_best_only=True,
                monitor='val_loss',
                mode='min',
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        return callbacks
    
    def plot_training_history(self, history, model_name):
        """绘制训练曲线"""
        plt.figure(figsize=(14, 5))
        
        # 损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='训练损失', linewidth=2, color='#1f77b4')
        plt.plot(history.history['val_loss'], label='验证损失', linewidth=2, color='#ff7f0e')
        plt.title(f'{model_name} - 损失曲线', fontsize=12, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # MAE 曲线
        plt.subplot(1, 2, 2)
        plt.plot(history.history['mae'], label='训练MAE', linewidth=2, color='#1f77b4')
        plt.plot(history.history['val_mae'], label='验证MAE', linewidth=2, color='#ff7f0e')
        plt.title(f'{model_name} - 平均绝对误差曲线', fontsize=12, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('MAE')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 保存图像
        plots_dir = os.path.join(NONLINEAR_CONFIG['model_dir'], 'training_plots')
        plot_path = os.path.join(plots_dir, f'{model_name}_training.png')
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return plot_path
    
    def train_model(self, model, model_name, X_train, y_train, X_val, y_val, X_test, y_test):
        """训练模型"""
        print(f"🎯 开始训练 {model_name}...")
        
        callbacks = self.get_callbacks(model_name)
        epochs = 100
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        self.history = history
        
        # 评估模型
        test_loss, test_mae, test_mse = model.evaluate(X_test, y_test, verbose=0)
        
        # 计算 R² 分数
        y_pred = model.predict(X_test, verbose=0)
        r2_score = self.calculate_r2_score(y_test, y_pred)
        
        # 绘制训练曲线
        plot_path = self.plot_training_history(history, model_name)
        
        model_data = {
            'test_loss': float(test_loss),
            'test_mae': float(test_mae),
            'test_mse': float(test_mse),
            'test_r2': float(r2_score),
            'model_path': callbacks[0].filepath,
            'plot_path': plot_path,
            'parameters': model.count_params()
        }
        
        # 保存训练结果
        self.save_training_results(model_name, model_data)
        
        model_info = {
            'name': model_name,
            'model': model,
            'history': history,
            'test_loss': test_loss,
            'test_mae': test_mae,
            'test_r2': r2_score,
            'plot_path': plot_path,
            'model_path': callbacks[0].filepath,
            'parameters': model.count_params()
        }
        
        print(f"✅ {model_name} 训练完成！")
        print(f"   📊 测试损失 (MSE): {test_loss:.6f}")
        print(f"   📊 测试 MAE: {test_mae:.6f}")
        print(f"   📊 测试 R²: {r2_score:.4f}")
        
        return model_info
    
    def calculate_r2_score(self, y_true, y_pred):
        """计算 R² 分数"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        return np.mean(r2)
    
    def save_training_results(self, model_name, model_data):
        """保存训练结果"""
        results_path = os.path.join(NONLINEAR_CONFIG['model_dir'], 'training_results.json')
        
        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                results = json.load(f)
        else:
            results = {}
        
        results[model_name] = model_data
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
    
    def train(self, force_retrain=False):
        """训练模型主函数"""
        print("🚀 开始训练 Transformer 非线性系统回归模型...")
        
        # 生成或加载数据
        generator = NonlinearDataGenerator(n_inputs=5, n_outputs=3, n_samples=10000)
        X_train, X_val, X_test, y_train, y_val, y_test = generator.load_or_generate_data()
        
        n_inputs = generator.n_inputs
        n_outputs = generator.n_outputs
        
        # 创建模型
        model = self.create_model(n_inputs, n_outputs)
        
        print(f"📐 Transformer 模型参数数量: {model.count_params():,}")
        
        # 训练模型
        model_info = self.train_model(
            model, 'Transformer_Regression',
            X_train, y_train, X_val, y_val, X_test, y_test
        )
        
        self.model_info['Transformer_Regression'] = model_info
        
        return model_info


def train_transformer(force_retrain=False):
    """训练 Transformer 模型（兼容接口）"""
    trainer = TransformerTrainer()
    return trainer.train(force_retrain=force_retrain)


if __name__ == "__main__":
    train_transformer()

