import os
import json
from src.config import FLOWER_CONFIG


def check_training_status():
    """检查所有模型的训练状态"""
    status = {}

    # 模型列表
    models = ['VGG16_Transfer', 'ResNet50_Transfer', 'MobileNetV2_Finetune']

    for model_name in models:
        model_path = os.path.join(
            FLOWER_CONFIG['model_dir'],
            'saved_models',
            f'{model_name.lower()}_model.keras'
        )

        plot_path = os.path.join(
            FLOWER_CONFIG['model_dir'],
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


def get_training_results():
    """获取训练结果，如果文件不存在则创建基础结构"""
    results_path = os.path.join(FLOWER_CONFIG['model_dir'], 'training_results.json')

    if not os.path.exists(results_path):
        # 创建基础结构
        base_structure = {
            'VGG16_Transfer': {},
            'ResNet50_Transfer': {},
            'MobileNetV2_Finetune': {},
            'best_model': {},
            'best_by_accuracy': {}
        }

        # 保存基础结构
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(base_structure, f, indent=2, ensure_ascii=False)

        print(f"✅ 创建训练结果文件: {results_path}")

    # 读取文件
    with open(results_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def update_training_results(model_name, model_data):
    """更新单个模型的训练结果"""
    results = get_training_results()

    if model_name in results:
        results[model_name].update(model_data)

        # 如果这是新训练的模型，更新最佳模型信息
        if 'test_accuracy' in model_data:
            update_best_model(results, model_name, model_data['test_accuracy'])

    # 保存更新
    results_path = os.path.join(FLOWER_CONFIG['model_dir'], 'training_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"✅ 更新 {model_name} 的训练结果")


def update_best_model(results, model_name, accuracy):
    """更新最佳模型信息"""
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
            import shutil
            from src.config import FLOWER_CONFIG

            model_dir = FLOWER_CONFIG['model_dir']
            saved_models_dir = os.path.join(model_dir, 'saved_models')

            source_model = os.path.join(saved_models_dir, f'{model_name.lower()}_model.keras')
            target_model = os.path.join(saved_models_dir, 'best_model.keras')

            if os.path.exists(source_model):
                shutil.copy2(source_model, target_model)
                print(f"✅ 已设置 {model_name} 为最佳模型: {target_model}")
            else:
                print(f"⚠️ 警告: 源模型文件不存在: {source_model}")

        except Exception as e:
            print(f"⚠️ 复制最佳模型文件时出错: {e}")

        print(f"🎉 新的最佳模型: {model_name} (准确率: {accuracy:.4f})")