"""
非线性系统预测器
支持正向预测（输入→输出）和反向预测（输出→输入）
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
import joblib

# 修复导入路径：支持直接运行和作为模块导入
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.config import NONLINEAR_CONFIG
from .data_loader import NonlinearDataLoader
from .transformer_trainer import TransformerBlock


class NonlinearPredictor:
    """非线性系统预测器"""
    
    def __init__(self):
        self.model = None
        self.input_scaler = None
        self.output_scaler = None
        self.n_inputs = None
        self.n_outputs = None
        self.model_loaded = False
        
    def load_model(self):
        """加载训练好的模型"""
        if self.model_loaded:
            return True
        
        try:
            # 加载数据加载器以获取标准化器
            loader = NonlinearDataLoader()
            # 调用 load_data 来初始化标准化器
            _ = loader.load_data()
            self.input_scaler, self.output_scaler = loader.get_scalers()
            self.n_inputs, self.n_outputs = loader.get_dimensions()
            
            # 检查标准化器是否加载成功
            if self.input_scaler is None or self.output_scaler is None:
                raise ValueError("标准化器加载失败，请先运行数据生成器")
            
            # 加载模型
            model_path = os.path.join(
                NONLINEAR_CONFIG['model_dir'],
                'saved_models',
                'transformer_regression_model.keras'
            )
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"模型文件不存在: {model_path}\n请先训练模型")
            
            # 加载模型时需要提供自定义层
            self.model = keras.models.load_model(
                model_path, 
                compile=False,
                custom_objects={'TransformerBlock': TransformerBlock}
            )
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss="mse",
                metrics=["mae", "mse"]
            )
            
            self.model_loaded = True
            print("✅ 模型加载成功")
            return True
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict(self, inputs):
        """
        正向预测：根据输入预测输出
        
        参数:
            inputs: 输入数据 (n_samples, n_inputs) 或 (n_inputs,)
        
        返回:
            outputs: 预测输出 (n_samples, n_outputs) 或 (n_outputs,)
            mse: 均方误差（如果有真实值）
        """
        if not self.model_loaded:
            if not self.load_model():
                return None, None
        
        # 确保输入是二维数组
        inputs = np.array(inputs)
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)
        
        # 标准化输入
        inputs_scaled = self.input_scaler.transform(inputs)
        
        # 预测
        outputs_scaled = self.model.predict(inputs_scaled, verbose=0)
        
        # 反标准化输出
        outputs = self.output_scaler.inverse_transform(outputs_scaled)
        
        # 如果是单样本，返回一维数组
        if outputs.shape[0] == 1:
            outputs = outputs[0]
        
        return outputs, None
    
    def inverse_predict(self, target_outputs, initial_inputs=None, max_iterations=100, tolerance=1e-4):
        """
        反向预测：根据目标输出确定输入
        
        参数:
            target_outputs: 目标输出 (n_outputs,) 或 (1, n_outputs)
            initial_inputs: 初始输入猜测 (n_inputs,)，如果为None则随机初始化
            max_iterations: 最大迭代次数
            tolerance: 收敛容差
        
        返回:
            predicted_inputs: 预测的输入 (n_inputs,)
            predicted_outputs: 实际预测的输出 (n_outputs,)
            mse: 预测输出与目标输出的均方误差
            iterations: 迭代次数
        """
        if not self.model_loaded:
            if not self.load_model():
                return None, None, None, None
        
        # 确保目标输出是二维数组
        target_outputs = np.array(target_outputs)
        if target_outputs.ndim == 1:
            target_outputs = target_outputs.reshape(1, -1)
        
        # 标准化目标输出
        target_outputs_scaled = self.output_scaler.transform(target_outputs)
        
        # 初始化输入
        if initial_inputs is None:
            # 随机初始化
            inputs_scaled = np.random.uniform(-1, 1, (1, self.n_inputs))
        else:
            inputs_scaled = self.input_scaler.transform(initial_inputs.reshape(1, -1))
        
        # 使用梯度下降优化
        inputs_var = tf.Variable(inputs_scaled, dtype=tf.float32)
        optimizer = tf.optimizers.Adam(learning_rate=0.1)
        
        best_inputs = None
        best_loss = float('inf')
        
        for iteration in range(max_iterations):
            with tf.GradientTape() as tape:
                # 预测输出
                pred_outputs_scaled = self.model(inputs_var, training=False)
                
                # 计算损失
                loss = tf.reduce_mean(tf.square(pred_outputs_scaled - target_outputs_scaled))
            
            # 计算梯度并更新
            gradients = tape.gradient(loss, inputs_var)
            optimizer.apply_gradients([(gradients, inputs_var)])
            
            # 限制输入范围（标准化后的范围大约在-3到3之间）
            inputs_var.assign(tf.clip_by_value(inputs_var, -3.0, 3.0))
            
            current_loss = loss.numpy()
            
            if current_loss < best_loss:
                best_loss = current_loss
                best_inputs = inputs_var.numpy().copy()
            
            # 检查收敛
            if current_loss < tolerance:
                break
        
        # 反标准化输入
        predicted_inputs = self.input_scaler.inverse_transform(best_inputs)
        predicted_inputs = predicted_inputs[0]
        
        # 计算实际预测输出
        predicted_outputs_scaled = self.model(best_inputs, training=False).numpy()
        predicted_outputs = self.output_scaler.inverse_transform(predicted_outputs_scaled)[0]
        
        # 计算MSE
        mse = np.mean((predicted_outputs - target_outputs[0]) ** 2)
        
        return predicted_inputs, predicted_outputs, mse, iteration + 1
    
    def batch_predict(self, inputs):
        """
        批量预测
        
        参数:
            inputs: 输入数据 (n_samples, n_inputs)
        
        返回:
            outputs: 预测输出 (n_samples, n_outputs)
            mse_list: 每个样本的MSE（如果有真实值）
        """
        if not self.model_loaded:
            if not self.load_model():
                return None, None
        
        inputs = np.array(inputs)
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)
        
        # 标准化输入
        inputs_scaled = self.input_scaler.transform(inputs)
        
        # 批量预测
        outputs_scaled = self.model.predict(inputs_scaled, verbose=0)
        
        # 反标准化输出
        outputs = self.output_scaler.inverse_transform(outputs_scaled)
        
        return outputs, None
    
    def calculate_mse(self, predicted, actual):
        """计算均方误差"""
        if predicted is None or actual is None:
            return None
        
        predicted = np.array(predicted)
        actual = np.array(actual)
        
        if predicted.ndim == 1:
            predicted = predicted.reshape(1, -1)
        if actual.ndim == 1:
            actual = actual.reshape(1, -1)
        
        mse = np.mean((predicted - actual) ** 2, axis=1)
        return mse


def nonlinear_predictor():
    """创建预测器实例（兼容接口）"""
    predictor = NonlinearPredictor()
    predictor.load_model()
    return predictor


if __name__ == "__main__":
    # 测试预测器
    predictor = NonlinearPredictor()
    if predictor.load_model():
        # 测试正向预测
        test_input = np.random.uniform(-3, 3, predictor.n_inputs)
        output, _ = predictor.predict(test_input)
        print(f"输入: {test_input}")
        print(f"预测输出: {output}")
        
        # 测试反向预测
        target_output = output
        predicted_input, predicted_output, mse, iterations = predictor.inverse_predict(target_output)
        print(f"\n目标输出: {target_output}")
        print(f"预测输入: {predicted_input}")
        print(f"实际输出: {predicted_output}")
        print(f"MSE: {mse:.6f}")
        print(f"迭代次数: {iterations}")

