import pandas as pd
import numpy as np
import joblib
import os
import tensorflow as tf
from tensorflow import keras

from src.config import TITANIC_CONFIG


class TitanicPredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.feature_columns = None
        self.load_model()

    def load_model(self):
        """加载最佳模型和预处理器"""
        try:
            # 加载预处理器
            processed_path = TITANIC_CONFIG['processed_data_path']
            preprocessor_path = os.path.join(processed_path, 'preprocessor.pkl')

            if os.path.exists(preprocessor_path):
                preprocessor_data = joblib.load(preprocessor_path)
                self.preprocessor = preprocessor_data
                print("✅ 预处理器加载成功")
            else:
                print("❌ 预处理器文件不存在")
                return False

            # 加载最佳模型
            model_dir = TITANIC_CONFIG['model_dir']
            results_path = os.path.join(model_dir, 'training_results.json')

            if os.path.exists(results_path):
                import json
                with open(results_path, 'r', encoding='utf-8') as f:
                    results = json.load(f)

                best_model_info = results.get('best_model', {})
                best_model_name = best_model_info.get('name', '')

                if best_model_name:
                    model_path = os.path.join(model_dir, 'saved_models', f'{best_model_name.lower()}_model.keras')
                    if os.path.exists(model_path):
                        self.model = keras.models.load_model(model_path)
                        print(f"✅ 加载最佳模型: {best_model_name}")
                        return True

            # 如果找不到最佳模型，尝试按优先级加载任意模型
            saved_models_dir = os.path.join(model_dir, 'saved_models')
            if os.path.exists(saved_models_dir):
                # 新模型名称列表
                new_model_names = [
                    'pretrained_mlp_model.keras',
                    'autoencoder_pretrained_model.keras',
                    'transformer_pretrained_model.keras'
                ]

                # 先尝试加载新模型
                for model_name in new_model_names:
                    model_path = os.path.join(saved_models_dir, model_name)
                    if os.path.exists(model_path):
                        self.model = keras.models.load_model(model_path)
                        print(f"✅ 加载模型: {model_name}")
                        return True

                # 如果没有新模型，加载任意可用的模型文件
                model_files = [f for f in os.listdir(saved_models_dir) if f.endswith('.keras')]
                if model_files:
                    model_path = os.path.join(saved_models_dir, model_files[0])
                    self.model = keras.models.load_model(model_path)
                    print(f"✅ 加载模型: {model_files[0]}")
                    return True

            print("❌ 未找到可用的模型文件")
            return False

        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            return False

    def prepare_features(self, passenger_data):
        """准备特征数据 - 修复版本"""
        # 特征顺序与训练时一致
        features_to_use = [
            'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare',
            'Embarked', 'Title', 'FamilySize', 'IsAlone',
            'FareGroup', 'AgeGroup', 'Deck'
        ]

        # 创建DataFrame以保持结构一致
        feature_dict = {}
        for feature in features_to_use:
            value = passenger_data.get(feature, 0)

            # 处理分类变量编码
            if feature in ['Sex', 'Embarked', 'Title', 'Deck']:
                if self.preprocessor and 'label_encoders' in self.preprocessor:
                    encoder = self.preprocessor['label_encoders'].get(feature)
                    if encoder:
                        try:
                            # 处理未见过的类别
                            if value not in encoder.classes_:
                                value = 'Unknown'
                            value = encoder.transform([value])[0]
                        except:
                            value = 0
                else:
                    # 简单的编码映射
                    encoding_map = {
                        'Sex': {'male': 0, 'female': 1},
                        'Embarked': {'S': 0, 'C': 1, 'Q': 2},
                        'Title': {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Rare': 4},
                        'Deck': {'Unknown': 0}
                    }
                    value = encoding_map.get(feature, {}).get(value, 0)

            feature_dict[feature] = value

        # 创建DataFrame
        features_df = pd.DataFrame([feature_dict])

        # 数值特征标准化 - 关键修复！
        numerical_cols = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']
        if self.preprocessor and 'scaler' in self.preprocessor:
            scaler = self.preprocessor['scaler']
            # 确保只对存在的数值列进行标准化
            existing_numerical_cols = [col for col in numerical_cols if col in features_df.columns]
            if existing_numerical_cols:
                features_df[existing_numerical_cols] = scaler.transform(features_df[existing_numerical_cols])

        print(f"🔍 预测特征: {features_df.values.tolist()}")
        return features_df.values  # 返回numpy数组

    def predict_survival(self, passenger_data):
        """预测生存概率"""
        try:
            if self.model is None:
                print("❌ 模型未加载")
                return 0.5

            # 准备特征
            features = self.prepare_features(passenger_data)

            # 检查特征维度
            expected_shape = self.model.input_shape[1]
            if features.shape[1] != expected_shape:
                print(f"❌ 特征维度不匹配: 输入{features.shape[1]}，期望{expected_shape}")
                return self.fallback_prediction(passenger_data)

            # 进行预测
            prediction = self.model.predict(features, verbose=0)
            survival_prob = float(prediction[0][0])

            print(f"🎯 模型预测结果: {survival_prob:.4f}")

            return survival_prob

        except Exception as e:
            print(f"❌ 预测失败: {e}")
            import traceback
            traceback.print_exc()
            # 返回基于简单规则的fallback预测
            return self.fallback_prediction(passenger_data)

    def fallback_prediction(self, passenger_data):
        """简单的fallback预测规则"""
        prob = 0.5

        # 基于已知重要特征调整概率
        if passenger_data.get('Sex') == 'female':
            prob += 0.3
        if passenger_data.get('Pclass') == 1:
            prob += 0.2
        if passenger_data.get('Age', 0) < 18:
            prob += 0.1
        if passenger_data.get('Fare', 0) > 50:
            prob += 0.1

        # 确保概率在合理范围内
        return max(0.1, min(0.9, prob))


# 创建全局预测器实例
titanic_predictor = TitanicPredictor()