"""
非线性系统数据加载器
"""

import numpy as np
import pandas as pd
import os
import sys
import joblib
from sklearn.preprocessing import StandardScaler

# 修复导入路径：支持直接运行和作为模块导入
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.config import NONLINEAR_CONFIG


class NonlinearDataLoader:
    """加载非线性系统数据"""
    
    def __init__(self):
        self.input_scaler = None
        self.output_scaler = None
        self.n_inputs = None
        self.n_outputs = None
        
    def load_data(self, return_splits=False):
        """
        加载处理后的数据
        
        参数:
            return_splits: 如果为True，返回训练/验证/测试集；如果为False，返回所有数据
        
        返回:
            如果 return_splits=True: (X_train, X_val, X_test, y_train, y_val, y_test)
            如果 return_splits=False: (X_scaled, y_scaled)
        """
        processed_dir = NONLINEAR_CONFIG['processed_data_path']
        scaler_dir = os.path.join(processed_dir, 'scalers')
        
        # 检查处理后的数据是否存在
        X_train_path = os.path.join(processed_dir, 'X_train.npy')
        if os.path.exists(X_train_path):
            # 加载处理后的数据
            print("📁 从 processed 目录加载数据...")
            X_train = np.load(os.path.join(processed_dir, 'X_train.npy'))
            X_val = np.load(os.path.join(processed_dir, 'X_val.npy'))
            X_test = np.load(os.path.join(processed_dir, 'X_test.npy'))
            y_train = np.load(os.path.join(processed_dir, 'y_train.npy'))
            y_val = np.load(os.path.join(processed_dir, 'y_val.npy'))
            y_test = np.load(os.path.join(processed_dir, 'y_test.npy'))
            
            # 加载标准化器
            if os.path.exists(os.path.join(scaler_dir, 'input_scaler.pkl')):
                self.input_scaler = joblib.load(os.path.join(scaler_dir, 'input_scaler.pkl'))
                self.output_scaler = joblib.load(os.path.join(scaler_dir, 'output_scaler.pkl'))
            
            self.n_inputs = X_train.shape[1]
            self.n_outputs = y_train.shape[1]
            
            if return_splits:
                return (X_train, X_val, X_test, y_train, y_val, y_test)
            else:
                # 合并所有数据
                X_all = np.vstack([X_train, X_val, X_test])
                y_all = np.vstack([y_train, y_val, y_test])
                return X_all, y_all
        
        # 如果没有处理后的数据，尝试从raw目录加载并处理
        raw_dir = NONLINEAR_CONFIG['raw_data_path']
        csv_path = os.path.join(raw_dir, 'nonlinear_system_data.csv')
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"数据文件不存在: {csv_path}\n"
                f"请先运行 data_generator.py 生成数据"
            )
        
        print("📁 从 raw 目录加载数据并处理...")
        df = pd.read_csv(csv_path)
        
        # 分离输入和输出
        input_cols = [col for col in df.columns if col.startswith('input_')]
        output_cols = [col for col in df.columns if col.startswith('output_')]
        
        X = df[input_cols].values
        y = df[output_cols].values
        
        self.n_inputs = len(input_cols)
        self.n_outputs = len(output_cols)
        
        # 标准化
        if self.input_scaler is None:
            self.input_scaler = StandardScaler()
            self.output_scaler = StandardScaler()
            X_scaled = self.input_scaler.fit_transform(X)
            y_scaled = self.output_scaler.fit_transform(y)
        else:
            X_scaled = self.input_scaler.transform(X)
            y_scaled = self.output_scaler.transform(y)
        
        return X_scaled, y_scaled
    
    def get_scalers(self):
        """获取标准化器"""
        return self.input_scaler, self.output_scaler
    
    def get_dimensions(self):
        """获取输入输出维度"""
        return self.n_inputs, self.n_outputs

