"""时尚服饰分类训练状态工具"""

import json
import os
import shutil

from src.config import FASHION_CONFIG

FASHION_MODEL_NAMES = [
    'EfficientNetV2B0_Finetune',
    'DenseNet121_Transfer',
    'MobileNetV2_Transfer',
]


def ensure_fashion_directories():
    """确保模型保存相关目录存在"""
    base_dir = FASHION_CONFIG['model_dir']
    saved_models_dir = os.path.join(base_dir, 'saved_models')
    plots_dir = os.path.join(base_dir, 'training_plots')
    os.makedirs(saved_models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)


def _results_path():
    return os.path.join(FASHION_CONFIG['model_dir'], 'training_results.json')


def check_fashion_training_status():
    """检查各模型的训练状态"""
    status = {}
    ensure_fashion_directories()

    for model_name in FASHION_MODEL_NAMES:
        model_path = os.path.join(
            FASHION_CONFIG['model_dir'],
            'saved_models',
            f'{model_name.lower()}_model.keras',
        )
        plot_path = os.path.join(
            FASHION_CONFIG['model_dir'],
            'training_plots',
            f'{model_name}_training.png',
        )
        model_exists = os.path.exists(model_path)
        plot_exists = os.path.exists(plot_path)
        status[model_name] = {
            'model_exists': model_exists,
            'plot_exists': plot_exists,
            'fully_trained': model_exists and plot_exists,
        }

    return status


def get_fashion_training_results():
    """读取训练结果文件，若不存在则创建"""
    ensure_fashion_directories()
    results_path = _results_path()
    if not os.path.exists(results_path):
        base = {name: {} for name in FASHION_MODEL_NAMES}
        base['best_model'] = {}
        base['best_by_accuracy'] = {}
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(base, f, indent=2, ensure_ascii=False)
    with open(results_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def update_fashion_training_results(model_name, model_data):
    """更新指定模型的训练结果"""
    results = get_fashion_training_results()
    if model_name in results:
        results[model_name].update(model_data)
        if 'test_accuracy' in model_data:
            update_fashion_best_model(results, model_name, model_data['test_accuracy'])

    with open(_results_path(), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def update_fashion_best_model(results, model_name, accuracy):
    """根据准确率刷新最佳模型"""
    current_best = results.get('best_model', {})
    if accuracy > current_best.get('accuracy', 0):
        results['best_model'] = {
            'name': model_name,
            'accuracy': accuracy,
        }
        results['best_by_accuracy'] = results['best_model']
        # 同步保存 best_model.keras
        saved_models_dir = os.path.join(FASHION_CONFIG['model_dir'], 'saved_models')
        source = os.path.join(saved_models_dir, f'{model_name.lower()}_model.keras')
        target = os.path.join(saved_models_dir, 'best_model.keras')
        if os.path.exists(source):
            shutil.copy2(source, target)
            print(f"✅ 已将 {model_name} 设置为时尚服饰最佳模型 (accuracy={accuracy:.4f})")
        else:
            print(f"⚠️ 无法找到源模型文件: {source}")

