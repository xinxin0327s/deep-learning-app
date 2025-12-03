import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
import joblib

from src.config import TITANIC_CONFIG


class TitanicPreprocessor:
    def __init__(self):
        self.preprocessor = None
        self.feature_columns = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.age_medians = None
        self.fare_medians = None

    def load_raw_data(self):
        """加载原始数据"""
        raw_path = TITANIC_CONFIG['raw_data_path']
        train_df = pd.read_csv(os.path.join(raw_path, 'train.csv'))
        test_df = pd.read_csv(os.path.join(raw_path, 'test.csv'))

        print(f"📊 训练数据形状: {train_df.shape}")
        print(f"📊 测试数据形状: {test_df.shape}")

        return train_df, test_df

    def feature_engineering(self, df, is_train=True):
        """特征工程"""
        df_processed = df.copy()

        # 1. 处理姓名特征 - 提取头衔
        df_processed['Title'] = df_processed['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        title_mapping = {
            "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
            "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare",
            "Mlle": "Miss", "Ms": "Miss", "Lady": "Rare", "Countess": "Rare",
            "Don": "Rare", "Dona": "Rare", "Mme": "Mrs", "Jonkheer": "Rare",
            "Sir": "Rare", "Capt": "Rare"
        }
        df_processed['Title'] = df_processed['Title'].map(title_mapping)

        # 2. 处理家庭大小
        df_processed['FamilySize'] = df_processed['SibSp'] + df_processed['Parch'] + 1
        df_processed['IsAlone'] = (df_processed['FamilySize'] == 1).astype(int)

        # 3. 处理年龄缺失值
        if is_train:
            self.age_medians = df_processed.groupby('Title')['Age'].median()

        df_processed['Age'] = df_processed.apply(
            lambda x: x['Age'] if pd.notnull(x['Age']) else self.age_medians.get(x['Title'],
                                                                                 df_processed['Age'].median()),
            axis=1
        )

        # 4. 处理票价缺失值
        if is_train:
            self.fare_medians = df_processed.groupby('Pclass')['Fare'].median()

        df_processed['Fare'] = df_processed.apply(
            lambda x: x['Fare'] if pd.notnull(x['Fare']) else self.fare_medians.get(x['Pclass'],
                                                                                    df_processed['Fare'].median()),
            axis=1
        )

        # 5. 处理船舱信息
        df_processed['Deck'] = df_processed['Cabin'].str[0].fillna('Unknown')

        # 6. 处理登船港口缺失值
        df_processed['Embarked'] = df_processed['Embarked'].fillna('S')

        # 7. 创建票价分组
        if is_train:
            fare_bins = pd.qcut(df_processed['Fare'], 4, retbins=True, labels=[1, 2, 3, 4])[1]
            self.fare_bins = fare_bins
        else:
            fare_bins = self.fare_bins

        df_processed['FareGroup'] = pd.cut(df_processed['Fare'], bins=fare_bins, labels=[1, 2, 3, 4],
                                           include_lowest=True)
        df_processed['FareGroup'] = df_processed['FareGroup'].astype(int)

        # 8. 创建年龄分组
        age_bins = [0, 12, 18, 35, 60, 100]
        df_processed['AgeGroup'] = pd.cut(df_processed['Age'], bins=age_bins, labels=[1, 2, 3, 4, 5])
        df_processed['AgeGroup'] = df_processed['AgeGroup'].astype(int)

        print("✅ 特征工程完成")
        return df_processed

    def prepare_features(self, df, is_train=True):
        """准备最终特征"""
        features_to_use = [
            'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare',
            'Embarked', 'Title', 'FamilySize', 'IsAlone',
            'FareGroup', 'AgeGroup', 'Deck'
        ]

        df_features = df[features_to_use].copy()

        # 分类变量编码
        categorical_cols = ['Sex', 'Embarked', 'Title', 'Deck']
        for col in categorical_cols:
            if col in df_features.columns:
                if is_train:
                    le = LabelEncoder()
                    df_features[col] = le.fit_transform(df_features[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    le = self.label_encoders.get(col)
                    if le is not None:
                        # 处理未见过的类别
                        df_features[col] = df_features[col].astype(str).apply(
                            lambda x: x if x in le.classes_ else 'Unknown'
                        )
                        le_classes = list(le.classes_) + ['Unknown']
                        le = LabelEncoder().fit(le_classes)
                        df_features[col] = le.transform(df_features[col])
                    else:
                        df_features[col] = LabelEncoder().fit_transform(df_features[col].astype(str))

        # 数值特征标准化
        numerical_cols = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']
        if is_train:
            df_features[numerical_cols] = self.scaler.fit_transform(df_features[numerical_cols])
        else:
            df_features[numerical_cols] = self.scaler.transform(df_features[numerical_cols])

        print(f"📊 最终特征形状: {df_features.shape}")
        return df_features

    def split_data(self, features, target):
        """划分数据集"""
        X_temp, X_test, y_temp, y_test = train_test_split(
            features, target,
            test_size=TITANIC_CONFIG['test_size'],
            random_state=TITANIC_CONFIG['random_state'],
            stratify=target
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=TITANIC_CONFIG['val_size'],
            random_state=TITANIC_CONFIG['random_state'],
            stratify=y_temp
        )

        print(f"📊 数据划分完成:")
        print(f"   训练集: {X_train.shape[0]} 样本")
        print(f"   验证集: {X_val.shape[0]} 样本")
        print(f"   测试集: {X_test.shape[0]} 样本")

        return X_train, X_val, X_test, y_train, y_val, y_test

    def save_processed_data(self, X_train, X_val, X_test, y_train, y_val, y_test, X_original_test=None):
        """保存处理后的数据"""
        save_path = TITANIC_CONFIG['processed_data_path']
        os.makedirs(save_path, exist_ok=True)

        # 保存为CSV
        X_train.to_csv(os.path.join(save_path, 'X_train.csv'), index=False)
        X_val.to_csv(os.path.join(save_path, 'X_val.csv'), index=False)
        X_test.to_csv(os.path.join(save_path, 'X_test.csv'), index=False)
        y_train.to_csv(os.path.join(save_path, 'y_train.csv'), index=False)
        y_val.to_csv(os.path.join(save_path, 'y_val.csv'), index=False)
        y_test.to_csv(os.path.join(save_path, 'y_test.csv'), index=False)

        if X_original_test is not None:
            X_original_test.to_csv(os.path.join(save_path, 'X_original_test.csv'), index=False)

        # 保存预处理对象
        joblib.dump({
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'age_medians': self.age_medians,
            'fare_medians': self.fare_medians,
            'fare_bins': self.fare_bins
        }, os.path.join(save_path, 'preprocessor.pkl'))

        print(f"💾 处理后的数据已保存到: {save_path}")

    def run_preprocessing(self):
        """运行完整的预处理流程"""
        print("🔄 开始Titanic数据预处理...")

        # 1. 加载数据
        train_df, original_test_df = self.load_raw_data()

        # 2. 特征工程
        train_processed = self.feature_engineering(train_df, is_train=True)
        test_processed = self.feature_engineering(original_test_df, is_train=False)

        # 3. 准备特征和目标
        X = self.prepare_features(train_processed, is_train=True)
        y = train_processed[TITANIC_CONFIG['target_column']]
        X_original_test = self.prepare_features(test_processed, is_train=False)

        # 4. 划分数据
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X, y)

        # 5. 保存数据
        self.save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test, X_original_test)

        print("✅ Titanic数据预处理完成!")

        return X_train, X_val, X_test, y_train, y_val, y_test, X_original_test