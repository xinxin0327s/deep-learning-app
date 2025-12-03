import os
import json
import shutil
from src.config import TITANIC_CONFIG


def check_titanic_training_status():
    """检查Titanic模型的训练状态"""
    status = {}

    # Titanic模型列表
    models = ['DNN_Standard', 'DNN_WideDeep', 'DNN_Residual']

    for model_name in models:
        model_path = os.path.join(
            TITANIC_CONFIG['model_dir'],
            'saved_models',
            f'{model_name.lower()}_model.keras'
        )

        plot_path = os.path.join(
            TITANIC_CONFIG['model_dir'],
            'training_plots',
            f'{model_name}_training.png'
        )

        # 检查模型文件和训练曲线是否存在
        model_exists = os.path.exists(model_path)
        plot_exists = os.path.exists(plot_path)

        status[model_name] = {
            'model_exists': model_exists,
            'plot_exists': plot_exists,
            'fully_trained': model_exists and plot_exists
        }

    return status


def get_titanic_training_results():
    """获取Titanic训练结果，如果文件不存在则创建基础结构"""
    results_path = os.path.join(TITANIC_CONFIG['model_dir'], 'training_results.json')

    if not os.path.exists(results_path):
        # 创建基础结构
        base_structure = {
            'DNN_Standard': {},
            'DNN_WideDeep': {},
            'DNN_Residual': {},
            'best_model': {},
            'best_by_accuracy': {}
        }

        # 确保目录存在
        os.makedirs(os.path.dirname(results_path), exist_ok=True)

        # 保存基础结构
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(base_structure, f, indent=2, ensure_ascii=False)

        print(f"✅ 创建Titanic训练结果文件: {results_path}")

    # 读取文件
    with open(results_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def update_titanic_training_results(model_name, model_data):
    """更新单个Titanic模型的训练结果"""
    results = get_titanic_training_results()

    if model_name in results:
        results[model_name].update(model_data)

        # 如果这是新训练的模型，更新最佳模型信息
        if 'test_accuracy' in model_data:
            update_titanic_best_model(results, model_name, model_data['test_accuracy'])

    # 保存更新
    results_path = os.path.join(TITANIC_CONFIG['model_dir'], 'training_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"✅ 更新 {model_name} 的训练结果")


def update_titanic_best_model(results, model_name, accuracy):
    """更新Titanic最佳模型信息"""
    current_best = results.get('best_model', {})
    current_best_accuracy = current_best.get('accuracy', 0)

    if accuracy > current_best_accuracy:
        # 更新最佳模型信息
        results['best_model'] = {
            'name': model_name,
            'accuracy': accuracy
        }
        results['best_by_accuracy'] = {
            'name': model_name,
            'accuracy': accuracy
        }

        # 复制最佳模型文件为 best_model.keras
        try:
            model_dir = TITANIC_CONFIG['model_dir']
            saved_models_dir = os.path.join(model_dir, 'saved_models')

            source_model = os.path.join(saved_models_dir, f'{model_name.lower()}_model.keras')
            target_model = os.path.join(saved_models_dir, 'best_model.keras')

            if os.path.exists(source_model):
                shutil.copy2(source_model, target_model)
                print(f"✅ 已设置 {model_name} 为Titanic最佳模型: {target_model}")
            else:
                print(f"⚠️ 警告: 源模型文件不存在: {source_model}")

        except Exception as e:
            print(f"⚠️ 复制Titanic最佳模型文件时出错: {e}")

        print(f"🎉 新的Titanic最佳模型: {model_name} (准确率: {accuracy:.4f})")


def ensure_titanic_directories():
    """确保Titanic所需目录存在"""
    directories = [
        TITANIC_CONFIG['model_dir'],
        os.path.join(TITANIC_CONFIG['model_dir'], 'saved_models'),
        os.path.join(TITANIC_CONFIG['model_dir'], 'training_plots')
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ 确保目录存在: {directory}")


if __name__ == "__main__":
    # 测试功能
    ensure_titanic_directories()
    status = check_titanic_training_status()
    print("Titanic训练状态:", status)