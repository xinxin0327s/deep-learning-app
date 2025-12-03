"""Fashion-MNIST 数据加载与预处理工具（支持灰度idx格式）"""

import os
import sys
import struct
import urllib.request
from typing import Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# 修复导入路径：支持直接运行和作为模块导入
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.config import FASHION_CONFIG

_RAW_CACHE = None


def _load_idx_file(filepath):
    """加载IDX格式文件（Fashion-MNIST原始格式）"""
    with open(filepath, 'rb') as f:
        # 读取魔数
        magic = struct.unpack('>I', f.read(4))[0]
        # 读取维度数
        ndims = magic & 0xFF
        # 读取维度大小
        dims = []
        for _ in range(ndims):
            dims.append(struct.unpack('>I', f.read(4))[0])
        
        # 读取数据
        data = np.frombuffer(f.read(), dtype=np.uint8)
        # 重塑为正确的形状
        if ndims == 1:
            # 标签文件
            return data.reshape(dims[0])
        elif ndims == 3:
            # 图像文件 (num_images, height, width)
            return data.reshape(dims[0], dims[1], dims[2])
        else:
            raise ValueError(f"不支持的IDX维度数: {ndims}")
    
    return None


def _load_from_idx_files():
    """从手动下载的idx格式文件加载Fashion-MNIST数据"""
    data_path = FASHION_CONFIG['data_path']
    
    train_images_path = os.path.join(data_path, 'train-images-idx3-ubyte')
    train_labels_path = os.path.join(data_path, 'train-labels-idx1-ubyte')
    test_images_path = os.path.join(data_path, 't10k-images-idx3-ubyte')
    test_labels_path = os.path.join(data_path, 't10k-labels-idx1-ubyte')
    
    # 检查所有必需文件是否存在
    required_files = [train_images_path, train_labels_path, test_images_path, test_labels_path]
    if not all(os.path.exists(f) for f in required_files):
        missing = [f for f in required_files if not os.path.exists(f)]
        raise FileNotFoundError(
            f"未找到必需的idx格式文件。缺失文件: {[os.path.basename(f) for f in missing]}\n"
            f"请确保以下文件存在于 {data_path} 目录:\n"
            f"  - train-images-idx3-ubyte\n"
            f"  - train-labels-idx1-ubyte\n"
            f"  - t10k-images-idx3-ubyte\n"
            f"  - t10k-labels-idx1-ubyte"
        )
    
    try:
        print("从idx格式文件加载Fashion-MNIST灰度数据集...")
    except UnicodeEncodeError:
        print("Loading Fashion-MNIST grayscale dataset from idx files...")
    
    x_train_full = _load_idx_file(train_images_path)
    y_train_full = _load_idx_file(train_labels_path)
    x_test = _load_idx_file(test_images_path)
    y_test = _load_idx_file(test_labels_path)
    
    try:
        print(f"成功加载: 训练集 {len(x_train_full)} 张, 测试集 {len(x_test)} 张")
    except UnicodeEncodeError:
        print(f"Successfully loaded: {len(x_train_full)} training samples, {len(x_test)} test samples")
    
    return x_train_full, y_train_full, x_test, y_test


def _download_fashion_mnist(target_path, force=False):
    """下载 Fashion-MNIST npz 文件，包含多源兜底（备用方案）"""
    urls = [
        'https://storage.googleapis.com/tensorflow/tf-keras-datasets/fashion-mnist.npz',
        'https://ossci-datasets.s3.amazonaws.com/mnist/fashion-mnist.npz',
        'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/fashion-mnist.npz',
    ]
    tmp_path = target_path + '.download'
    if force and os.path.exists(target_path):
        os.remove(target_path)

    for url in urls:
        try:
            try:
                print(f'正在尝试从 {url} 下载 Fashion-MNIST...')
            except UnicodeEncodeError:
                print(f'Downloading Fashion-MNIST from {url}...')
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp_path, 'wb') as out:
                out.write(resp.read())
            os.replace(tmp_path, target_path)
            try:
                print(f'Fashion-MNIST 下载完成 -> {target_path}')
            except UnicodeEncodeError:
                print(f'Fashion-MNIST download completed -> {target_path}')
            return
        except Exception as exc:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            try:
                print(f'下载失败: {exc}')
            except UnicodeEncodeError:
                print(f'Download failed: {exc}')

    raise RuntimeError('无法从可用镜像下载 Fashion-MNIST，请检查网络或手动放置文件。')


def _load_raw_arrays():
    """加载 Fashion-MNIST 原始数据（优先使用手动下载的idx格式，否则使用npz）"""
    global _RAW_CACHE
    if _RAW_CACHE is not None:
        return _RAW_CACHE

    os.makedirs(FASHION_CONFIG['data_path'], exist_ok=True)
    
    # 优先尝试从idx格式文件加载（手动下载的灰度数据集）
    try:
        x_train_full, y_train_full, x_test, y_test = _load_from_idx_files()
    except (FileNotFoundError, ValueError) as exc:
        try:
            print(f"无法从idx文件加载: {exc}")
            print("尝试使用npz格式文件...")
        except UnicodeEncodeError:
            print(f"Cannot load from idx files: {exc}")
            print("Trying npz format files...")
        dataset_path = os.path.join(FASHION_CONFIG['data_path'], 'fashion-mnist.npz')
        if not os.path.exists(dataset_path):
            _download_fashion_mnist(dataset_path)

        try:
            with np.load(dataset_path, allow_pickle=False) as data:
                x_train_full = data['x_train']
                y_train_full = data['y_train']
                x_test = data['x_test']
                y_test = data['y_test']
        except Exception as exc2:
            try:
                print(f"读取 {dataset_path} 失败，尝试重新下载: {exc2}")
            except UnicodeEncodeError:
                print(f"Failed to read {dataset_path}, trying to re-download: {exc2}")
            _download_fashion_mnist(dataset_path, force=True)
            with np.load(dataset_path, allow_pickle=False) as data:
                x_train_full = data['x_train']
                y_train_full = data['y_train']
                x_test = data['x_test']
                y_test = data['y_test']

    # 训练集拆分出验证集
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=0.1667,  # 60000 -> 50000 train / 10000 val
        stratify=y_train_full,
        random_state=42,
    )

    _RAW_CACHE = {
        'x_train': x_train,
        'y_train': y_train,
        'x_val': x_val,
        'y_val': y_val,
        'x_test': x_test,
        'y_test': y_test,
    }
    return _RAW_CACHE


def _preprocess_image(image, training=False):
    """统一的图像预处理流程（灰度图像处理）"""
    # 确保图像是28x28的灰度图
    image = tf.cast(image, tf.float32)
    if len(image.shape) == 1:
        # 如果是展平的图像，重塑为28x28
        image = tf.reshape(image, (28, 28))
    elif len(image.shape) == 2:
        # 已经是2D，保持原样
        pass
    else:
        # 如果是3D，取第一个通道或重塑
        image = tf.reshape(image, (28, 28))
    
    # 添加通道维度 (28, 28) -> (28, 28, 1)
    image = tf.expand_dims(image, axis=-1)
    
    # 将灰度图转换为RGB（因为预训练模型需要3通道输入）
    image = tf.image.grayscale_to_rgb(image)
    
    # 调整大小到目标尺寸
    image = tf.image.resize(image, FASHION_CONFIG['image_size'])
    
    # 归一化到[0, 1]
    image = image / 255.0

    # 数据增强（仅在训练时）
    if training:
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, max_delta=0.1)
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)

    return tf.clip_by_value(image, 0.0, 1.0)


def _build_dataset(images, labels, training=False, batch_size=None):
    """构建 tf.data.Dataset"""
    batch_size = batch_size or FASHION_CONFIG['batch_size']
    ds = tf.data.Dataset.from_tensor_slices((images, labels))

    if training:
        ds = ds.shuffle(len(images), seed=42, reshuffle_each_iteration=True)

    def _map_fn(image, label):
        image = _preprocess_image(image, training=training)
        label = tf.cast(label, tf.int32)
        return image, label

    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def load_fashion_data(batch_size=None, force_reload=False) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """加载 Fashion-MNIST 数据集并返回训练/验证/测试集"""
    if force_reload:
        global _RAW_CACHE
        _RAW_CACHE = None

    raw = _load_raw_arrays()
    train_ds = _build_dataset(raw['x_train'], raw['y_train'], training=True, batch_size=batch_size)
    val_ds = _build_dataset(raw['x_val'], raw['y_val'], training=False, batch_size=batch_size)
    test_ds = _build_dataset(raw['x_test'], raw['y_test'], training=False, batch_size=batch_size)

    return train_ds, val_ds, test_ds


def get_fashion_class_names():
    """返回类别中英文映射"""
    return list(zip(FASHION_CONFIG['classes'], FASHION_CONFIG['class_names']))


def get_dataset_statistics():
    """返回基础数据统计信息"""
    raw = _load_raw_arrays()
    stats = {
        'train_samples': len(raw['x_train']),
        'val_samples': len(raw['x_val']),
        'test_samples': len(raw['x_test']),
        'image_size': FASHION_CONFIG['image_size'],
        'num_classes': FASHION_CONFIG['num_classes'],
    }
    return stats


def _cli(force_reload=False):
    """命令行入口：触发数据加载并输出统计信息"""
    train_ds, val_ds, test_ds = load_fashion_data(force_reload=force_reload)
    stats = get_dataset_statistics()
    try:
        print('Fashion-MNIST 灰度数据准备完成')
        data_path = FASHION_CONFIG['data_path']
        idx_files = [
            'train-images-idx3-ubyte', 'train-labels-idx1-ubyte',
            't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte'
        ]
        if all(os.path.exists(os.path.join(data_path, f)) for f in idx_files):
            print(f"数据来源：idx格式灰度文件（{data_path}）")
        else:
            print(f"数据文件：{os.path.join(data_path, 'fashion-mnist.npz')}")
        print(f"训练/验证/测试样本：{stats['train_samples']}/{stats['val_samples']}/{stats['test_samples']}")
        print(f"原始尺寸：28x28 灰度图，处理后：{stats['image_size']} RGB，类别数：{stats['num_classes']}")
    except UnicodeEncodeError:
        print('Fashion-MNIST grayscale data ready')
        data_path = FASHION_CONFIG['data_path']
        idx_files = [
            'train-images-idx3-ubyte', 'train-labels-idx1-ubyte',
            't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte'
        ]
        if all(os.path.exists(os.path.join(data_path, f)) for f in idx_files):
            print(f"Data source: idx format grayscale files ({data_path})")
        else:
            print(f"Data file: {os.path.join(data_path, 'fashion-mnist.npz')}")
        print(f"Train/Val/Test samples: {stats['train_samples']}/{stats['val_samples']}/{stats['test_samples']}")
        print(f"Original size: 28x28 grayscale, Processed: {stats['image_size']} RGB, Classes: {stats['num_classes']}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fashion-MNIST 数据加载脚本")
    parser.add_argument('--force-reload', action='store_true', help='强制重新下载并处理数据')
    args = parser.parse_args()

    _cli(force_reload=args.force_reload)

