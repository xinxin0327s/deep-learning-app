import tensorflow as tf
import os
from src.config import FLOWER_CONFIG


def load_flower_data():
    """
    加载花卉分类数据（使用train/val/test划分）
    返回: (train_generator, validation_generator, test_generator)
    """
    data_path = FLOWER_CONFIG['data_path']
    image_size = FLOWER_CONFIG['image_size']
    batch_size = FLOWER_CONFIG['batch_size']

    print(f"📁 加载数据从: {data_path}")
    print(f"📊 使用train/val/test标准划分")

    # 训练数据增强 - 增强数据多样性
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=30,  # 增加旋转范围
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.2,
        zoom_range=0.3,  # 增加缩放范围
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # 验证和测试数据预处理（只做归一化，不做增强）
    val_test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1. / 255
    )

    # 训练数据
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_path, 'train'),
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    # 验证数据
    validation_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_path, 'val'),
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    # 测试数据
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_path, 'test'),
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False  # 测试集不需要打乱
    )

    print(f"✅ 数据加载完成")
    print(f"   训练样本: {train_generator.samples}")
    print(f"   验证样本: {validation_generator.samples}")
    print(f"   测试样本: {test_generator.samples}")
    print(f"   类别数量: {len(train_generator.class_indices)}")

    return train_generator, validation_generator, test_generator

def get_flower_class_names():
    """获取花卉类别名称"""
    return FLOWER_CONFIG['classes']