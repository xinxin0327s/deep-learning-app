import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

from src.config import TITANIC_CONFIG


class TitanicDataLoader:
    def __init__(self):
        self.preprocessor = None
        self.feature_columns = None

    def load_processed_data(self):
        """加载处理后的数据"""
        processed_path = TITANIC_CONFIG['processed_data_path']

        try:
            X_train = pd.read_csv(os.path.join(processed_path, 'X_train.csv'))
            X_val = pd.read_csv(os.path.join(processed_path, 'X_val.csv'))
            X_test = pd.read_csv(os.path.join(processed_path, 'X_test.csv'))
            y_train = pd.read_csv(os.path.join(processed_path, 'y_train.csv')).squeeze()
            y_val = pd.read_csv(os.path.join(processed_path, 'y_val.csv')).squeeze()
            y_test = pd.read_csv(os.path.join(processed_path, 'y_test.csv')).squeeze()

            print("✅ 处理后的数据加载成功")
            return X_train, X_val, X_test, y_train, y_val, y_test

        except FileNotFoundError:
            print("❌ 处理后的数据不存在，请先运行预处理")
            return None

    def create_preprocessor(self, X_train):
        """创建数据预处理器"""
        # 定义数值型和分类型特征
        numerical_features = ['Age', 'SibSp', 'Parch', 'Fare', 'FamilySize']
        categorical_features = ['Pclass', 'Sex', 'Embarked', 'Title', 'IsAlone', 'FareGroup', 'AgeGroup']

        # 移除不存在的特征
        numerical_features = [col for col in numerical_features if col in X_train.columns]
        categorical_features = [col for col in categorical_features if col in X_train.columns]

        # 创建预处理管道
        numerical_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ]
        )

        # 拟合预处理器
        self.preprocessor.fit(X_train)

        print("✅ 数据预处理器创建完成")
        return self.preprocessor

    def transform_data(self, X):
        """转换数据"""
        if self.preprocessor is None:
            raise ValueError("预处理器未初始化，请先调用create_preprocessor")

        X_transformed = self.preprocessor.transform(X)
        return X_transformed

    def save_preprocessor(self):
        """保存预处理器"""
        if self.preprocessor is None:
            print("❌ 预处理器未初始化")
            return False

        preprocessor_path = os.path.join(TITANIC_CONFIG['model_dir'], 'preprocessor.joblib')
        joblib.dump(self.preprocessor, preprocessor_path)
        print(f"💾 预处理器已保存: {preprocessor_path}")
        return True

    def load_preprocessor(self):
        """加载预处理器"""
        preprocessor_path = os.path.join(TITANIC_CONFIG['model_dir'], 'preprocessor.joblib')

        if os.path.exists(preprocessor_path):
            self.preprocessor = joblib.load(preprocessor_path)
            print("✅ 预处理器加载成功")
            return True
        else:
            print("❌ 预处理器文件不存在")
            return False


def load_titanic_data():
    """加载Titanic数据（修复版本）- 避免双重预处理"""
    loader = TitanicDataLoader()
    data = loader.load_processed_data()

    if data is None:
        return None

    X_train, X_val, X_test, y_train, y_val, y_test = data

    print(f"📊 数据加载完成:")
    print(f"   训练集: {X_train.shape}")
    print(f"   验证集: {X_val.shape}")
    print(f"   测试集: {X_test.shape}")

    # 直接返回已经预处理好的数据，不再进行二次处理
    # 注意：这里返回的是DataFrame，因为preprocessor.py已经完成了所有预处理
    return (X_train, X_val, X_test, y_train, y_val, y_test)


if __name__ == "__main__":
    load_titanic_data()