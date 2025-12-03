import os

# 基础路径配置
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 花卉分类场景配置
FLOWER_CONFIG = {
    'data_path': os.path.join(BASE_DIR, 'data', 'flower_photos'),
    'model_dir': os.path.join(BASE_DIR, 'models', 'flowers'),
    'image_size': (224, 224),
    'batch_size': 32,
    'epochs': 30,
    'classes': ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips'],
    'test_data_path': os.path.join(BASE_DIR, 'data', 'flower_photos', 'test')
}

# Titanic生存预测场景配置
TITANIC_CONFIG = {
    'data_path': os.path.join(BASE_DIR, 'data', 'titanic'),
    'model_dir': os.path.join(BASE_DIR, 'models', 'titanic'),
    'raw_data_path': os.path.join(BASE_DIR, 'data', 'titanic', 'raw'),
    'processed_data_path': os.path.join(BASE_DIR, 'data', 'titanic', 'processed'),
    'splits_data_path': os.path.join(BASE_DIR, 'data', 'titanic', 'splits'),
    'target_column': 'Survived',
    'test_size': 0.2,
    'val_size': 0.2,
    'random_state': 42
}

# 时尚服饰分类场景配置（灰度数据集）
FASHION_CONFIG = {
    'data_path': os.path.join(BASE_DIR, 'data', 'fashion-mnist'),
    'model_dir': os.path.join(BASE_DIR, 'models', 'fashion'),
    'image_size': (224, 224),
    'batch_size': 32,
    'epochs': 30,
    # 10个类别（英文标识）
    'classes': ['tshirt', 'pants', 'pullover', 'dress', 'coat',
                'sandals', 'shirt', 'sneakers', 'bag', 'boots'],
    # 对应的中文名称：T恤，裤子，套头衫，连衣裙，外套，凉鞋，衬衫，运动鞋，包，靴子
    'class_names': ['T恤', '裤子', '套头衫', '连衣裙', '外套',
                   '凉鞋', '衬衫', '运动鞋', '包', '靴子'],
    'num_classes': 10,
    'grayscale': True,  # 数据集为灰度图像
    'color_mode': 'rgb',  # 模型输入转换为RGB（3通道）
    'original_size': (28, 28),  # 原始灰度图像尺寸
}

# 非线性系统回归预测场景配置（场景4）
NONLINEAR_CONFIG = {
    'data_path': os.path.join(BASE_DIR, 'data', 'nonlinear'),
    'model_dir': os.path.join(BASE_DIR, 'models', 'nonlinear'),
    'raw_data_path': os.path.join(BASE_DIR, 'data', 'nonlinear', 'raw'),
    'processed_data_path': os.path.join(BASE_DIR, 'data', 'nonlinear', 'processed'),
    'n_inputs': 5,
    'n_outputs': 3,
    'n_samples': 10000,
    'batch_size': 32,
    'epochs': 100,
    'embed_dim': 64,
    'num_heads': 4,
    'ff_dim': 128,
    'num_layers': 2,
    'random_state': 42
}

# 自动驾驶目标检测（场景5）配置
AUTODRIVE_CONFIG = {
    'data_path': os.path.join(BASE_DIR, 'data', 'autodrive'),
    'raw_image_path': os.path.join(
        BASE_DIR, 'data', 'autodrive', 'raw', 'data_object_image_2', 'training', 'image_2'
    ),
    'raw_label_path': os.path.join(
        BASE_DIR, 'data', 'autodrive', 'raw', 'data_object_label_2', 'training', 'label_2'
    ),
    'processed_path': os.path.join(BASE_DIR, 'data', 'autodrive', 'processed'),
    'processed_image_path': os.path.join(BASE_DIR, 'data', 'autodrive', 'processed', 'images'),
    'processed_label_path': os.path.join(BASE_DIR, 'data', 'autodrive', 'processed', 'labels'),
    'model_dir': os.path.join(BASE_DIR, 'models', 'autodrive'),
    'saved_model_path': os.path.join(BASE_DIR, 'models', 'autodrive', 'saved_models', 'best_yolo_model.pt'),
    'training_results_path': os.path.join(BASE_DIR, 'models', 'autodrive', 'training_results.json'),
    'training_plots_dir': os.path.join(BASE_DIR, 'models', 'autodrive', 'training_plots'),
    'yolo_data_yaml': os.path.join(BASE_DIR, 'data', 'autodrive', 'processed', 'yolo_data.yaml'),
    'image_size': 640,
    'batch_size': 16,
    'num_workers': 8,
    'epochs': 100,
    'learning_rate': 1e-3,
    'val_split': 0.1,
    'test_split': 0.1,
    'split_seed': 42,
    'classes': [
        'Car', 'Van', 'Truck', 'Pedestrian', 'Person_sitting',
        'Cyclist', 'Tram', 'Misc'
    ],
    'ignore_classes': ['DontCare']
}

# 数据库配置（支持环境变量，便于部署）
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'user': os.getenv('DB_USER', 'root'),
    'password': os.getenv('DB_PASSWORD', '123456'),
    'database': os.getenv('DB_NAME', 'dl_system')
}




# 设置Matplotlib中文字体
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False