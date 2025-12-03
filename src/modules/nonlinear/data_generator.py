"""
非线性系统数据生成器
生成多输入多输出的非线性系统数据用于训练和测试
"""

import numpy as np
import pandas as pd
import os
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# 修复导入路径：支持直接运行和作为模块导入
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.config import NONLINEAR_CONFIG


class NonlinearDataGenerator:
    """生成非线性系统数据"""
    
    def __init__(self, n_inputs=5, n_outputs=3, n_samples=10000):
        """
        初始化数据生成器
        
        参数:
            n_inputs: 输入维度（默认5）
            n_outputs: 输出维度（默认3）
            n_samples: 样本数量（默认10000）
        """
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.n_samples = n_samples
        self.input_scaler = StandardScaler()
        self.output_scaler = StandardScaler()
        
    def generate_nonlinear_system(self, X):
        """
        生成非线性系统输出
        使用复杂的非线性函数组合
        
        参数:
            X: 输入数据 (n_samples, n_inputs)
        
        返回:
            Y: 输出数据 (n_samples, n_outputs)
        """
        n_samples = X.shape[0]
        Y = np.zeros((n_samples, self.n_outputs))
        
        # 输出1: 复杂的非线性组合
        Y[:, 0] = (
            2 * np.sin(X[:, 0]) * np.cos(X[:, 1]) +
            0.5 * X[:, 2] ** 2 +
            np.exp(-0.1 * X[:, 3]) +
            0.3 * X[:, 0] * X[:, 1] +
            np.random.normal(0, 0.05, n_samples)
        )
        
        # 输出2: 多项式和非线性变换
        if self.n_inputs >= 4:
            Y[:, 1] = (
                X[:, 0] ** 2 + X[:, 1] ** 2 +
                0.5 * np.sin(X[:, 2] * np.pi) +
                0.3 * X[:, 3] * X[:, 0] +
                np.tanh(X[:, 0] + X[:, 1]) +
                np.random.normal(0, 0.05, n_samples)
            )
        else:
            Y[:, 1] = (
                X[:, 0] ** 2 + X[:, 1] ** 2 +
                0.5 * np.sin(X[:, 2] * np.pi) +
                np.random.normal(0, 0.05, n_samples)
            )
        
        # 输出3: 指数和对数组合
        if self.n_inputs >= 5:
            Y[:, 2] = (
                np.log(1 + np.abs(X[:, 0])) +
                0.5 * np.exp(-X[:, 1] ** 2) +
                0.3 * X[:, 2] * X[:, 4] +
                np.sqrt(np.abs(X[:, 3])) +
                np.random.normal(0, 0.05, n_samples)
            )
        else:
            Y[:, 2] = (
                np.log(1 + np.abs(X[:, 0])) +
                0.5 * np.exp(-X[:, 1] ** 2) +
                0.3 * X[:, 2] * X[:, 0] +
                np.random.normal(0, 0.05, n_samples)
            )
        
        return Y
    
    def generate_dataset(self, random_state=42):
        """
        生成完整的数据集
        
        返回:
            X: 输入数据
            Y: 输出数据
        """
        np.random.seed(random_state)
        
        # 生成输入数据（在合理范围内）
        X = np.random.uniform(-3, 3, (self.n_samples, self.n_inputs))
        
        # 生成输出数据
        Y = self.generate_nonlinear_system(X)
        
        return X, Y
    
    def save_data(self, X, y, data_dir):
        """保存数据到文件"""
        # 确保raw目录存在
        raw_dir = os.path.join(data_dir, 'raw')
        os.makedirs(raw_dir, exist_ok=True)
        
        # 保存为 CSV 到 raw 目录
        df_X = pd.DataFrame(X, columns=[f'input_{i+1}' for i in range(self.n_inputs)])
        df_y = pd.DataFrame(y, columns=[f'output_{i+1}' for i in range(self.n_outputs)])
        df = pd.concat([df_X, df_y], axis=1)
        
        csv_path = os.path.join(raw_dir, 'nonlinear_system_data.csv')
        df.to_csv(csv_path, index=False)
        print(f"✅ 原始数据已保存到: {csv_path}")
        
        return csv_path
    
    def load_or_generate_data(self, force_regenerate=False):
        """
        加载或生成数据
        
        参数:
            force_regenerate: 是否强制重新生成
        
        返回:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        # 确保数据目录结构存在
        data_dir = NONLINEAR_CONFIG['data_path']
        raw_dir = NONLINEAR_CONFIG['raw_data_path']
        processed_dir = NONLINEAR_CONFIG['processed_data_path']
        
        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(processed_dir, exist_ok=True)
        
        csv_path = os.path.join(raw_dir, 'nonlinear_system_data.csv')
        
        # 检查数据是否存在
        if os.path.exists(csv_path) and not force_regenerate:
            print("📁 加载已有数据...")
            df = pd.read_csv(csv_path)
            
            # 分离输入和输出
            input_cols = [col for col in df.columns if col.startswith('input_')]
            output_cols = [col for col in df.columns if col.startswith('output_')]
            
            X = df[input_cols].values
            y = df[output_cols].values
            
            self.n_inputs = len(input_cols)
            self.n_outputs = len(output_cols)
        else:
            print("🔄 生成新数据...")
            X, y = self.generate_dataset()
            self.save_data(X, y, data_dir)
        
        # 划分数据集
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42
        )
        
        # 标准化
        X_train_scaled = self.input_scaler.fit_transform(X_train)
        X_val_scaled = self.input_scaler.transform(X_val)
        X_test_scaled = self.input_scaler.transform(X_test)
        
        y_train_scaled = self.output_scaler.fit_transform(y_train)
        y_val_scaled = self.output_scaler.transform(y_val)
        y_test_scaled = self.output_scaler.transform(y_test)
        
        # 保存处理后的数据到 processed 目录
        import numpy as np
        np.save(os.path.join(processed_dir, 'X_train.npy'), X_train_scaled)
        np.save(os.path.join(processed_dir, 'X_val.npy'), X_val_scaled)
        np.save(os.path.join(processed_dir, 'X_test.npy'), X_test_scaled)
        np.save(os.path.join(processed_dir, 'y_train.npy'), y_train_scaled)
        np.save(os.path.join(processed_dir, 'y_val.npy'), y_val_scaled)
        np.save(os.path.join(processed_dir, 'y_test.npy'), y_test_scaled)
        
        # 保存标准化器到 processed 目录
        scaler_dir = os.path.join(processed_dir, 'scalers')
        os.makedirs(scaler_dir, exist_ok=True)
        joblib.dump(self.input_scaler, os.path.join(scaler_dir, 'input_scaler.pkl'))
        joblib.dump(self.output_scaler, os.path.join(scaler_dir, 'output_scaler.pkl'))
        
        print(f"✅ 数据划分完成:")
        print(f"   训练集: {X_train_scaled.shape[0]} 样本")
        print(f"   验证集: {X_val_scaled.shape[0]} 样本")
        print(f"   测试集: {X_test_scaled.shape[0]} 样本")
        print(f"✅ 处理后的数据已保存到: {processed_dir}")
        
        return (
            X_train_scaled, X_val_scaled, X_test_scaled,
            y_train_scaled, y_val_scaled, y_test_scaled
        )


def main():
    """主函数：生成数据"""
    import sys
    import io
    # 设置输出编码为UTF-8（如果可能）
    if sys.stdout.encoding != 'utf-8':
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        except:
            pass
    
    print("=" * 60)
    print("非线性系统数据生成器")
    print("=" * 60)
    
    generator = NonlinearDataGenerator(n_inputs=5, n_outputs=3, n_samples=10000)
    X_train, X_val, X_test, y_train, y_val, y_test = generator.load_or_generate_data()
    
    print("\n数据生成完成！")
    print(f"输入维度: {generator.n_inputs}")
    print(f"输出维度: {generator.n_outputs}")


if __name__ == "__main__":
    main()

