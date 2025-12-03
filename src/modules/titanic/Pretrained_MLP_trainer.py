import os
import sys
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
import numpy as np
from sklearn.preprocessing import OneHotEncoder

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from model_base import BaseTitanicTrainer


class PretrainedMLPTrainer(BaseTitanicTrainer):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim
        self.model_name = "Pretrained_MLP"
        self.pretrained_features = None

    def create_pretrained_features(self, X_train, y_train, X_val, X_test):
        """使用决策树创建预训练特征 - 修复参数问题"""
        print("🎯 使用决策树创建预训练特征...")

        try:
            from sklearn.ensemble import RandomForestClassifier

            # 使用随机森林进行预训练
            rf = RandomForestClassifier(
                n_estimators=50,
                max_depth=8,
                random_state=42
            )

            # 训练随机森林
            rf.fit(X_train, y_train)

            # 获取叶节点预测作为特征
            train_leaves = rf.apply(X_train)
            val_leaves = rf.apply(X_val)
            test_leaves = rf.apply(X_test)

            # 将叶节点转换为one-hot特征
            encoder = OneHotEncoder()
            train_features = encoder.fit_transform(train_leaves).toarray()
            val_features = encoder.transform(val_leaves).toarray()
            test_features = encoder.transform(test_leaves).toarray()

            print(f"✅ 预训练特征创建完成: {train_features.shape}")
            return train_features, val_features, test_features

        except Exception as e:
            print(f"⚠️ 预训练特征创建失败，使用原始特征: {e}")
            return X_train, X_val, X_test

    def build_model(self, input_dim=None):
        """基于预训练特征构建神经网络"""
        if input_dim is None:
            input_dim = self.input_dim

        inputs = layers.Input(shape=(input_dim,))

        # 特征精炼层
        x = layers.Dense(128, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        # 注意力机制
        attention = layers.Dense(128, activation='sigmoid')(x)
        x = layers.Multiply()([x, attention])

        # 深度特征提取
        x = layers.Dense(64, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)

        x = layers.Dense(32, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.1)(x)

        # 输出层
        outputs = layers.Dense(1, activation='sigmoid')(x)

        model = models.Model(inputs=inputs, outputs=outputs)

        optimizer = Adam(learning_rate=0.001)
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train(self, X_train, y_train, X_val, y_val, X_test, y_test, epochs=100):
        """训练模型 - 修复版本"""
        print(f"🚀 开始训练 {self.model_name}...")

        if hasattr(X_train, 'values'):
            X_train = X_train.values
            X_val = X_val.values
            X_test = X_test.values
        if hasattr(y_train, 'values'):
            y_train = y_train.values
            y_val = y_val.values
            y_test = y_test.values

        # 创建预训练特征 - 修复参数传递
        X_train_pretrained, X_val_pretrained, X_test_pretrained = self.create_pretrained_features(
            X_train, y_train, X_val, X_test  # 正确的参数顺序
        )

        # 根据实际特征维度构建模型
        actual_input_dim = X_train_pretrained.shape[1]
        model = self.build_model(input_dim=actual_input_dim)

        # 使用预训练特征进行训练
        model_info = self.train_model(
            model, self.model_name,
            X_train_pretrained, y_train,
            X_val_pretrained, y_val,
            X_test_pretrained, y_test
        )

        return model_info


def train_pretrained_mlp(X_train, y_train, X_val, y_val, X_test, y_test, epochs=100):
    """训练预训练MLP模型"""
    input_dim = X_train.shape[1]
    trainer = PretrainedMLPTrainer(input_dim)
    return trainer.train(X_train, y_train, X_val, y_val, X_test, y_test, epochs)